"""
Do earnings / revenue growth, sector strength or a wider odds range improve the scanner?

1. 10 years of daily prices for the whole liquid US market (as the scanner downloads them).
2. Adds, as known on each day (no look-ahead):
     growth : revenue and EPS growth vs the same quarter a year earlier, and its acceleration
              (SEC XBRL "frames": one file per concept and calendar quarter for every company).
              A quarter counts as known 45 days after it ends (90 days for Q4, from the 10-K).
     sector : the stock's Yahoo sector; the sector's median 3-month return minus the whole
              market's, the share of the sector above its 50-day average, and the stock's
              3-month return minus its sector's.
3. Splits real TREND and COIL trades (signal_scanner.simulate, real exits) by each.
4. Widens the odds model's candidates from 8% to 15% under the 60-day high, and refits it with
   and without the new inputs on data before the last 3 years; scores the 3 held-out years.
5. Checks whether the wider odds rank TREND trades 8-15% under the high as well as the near ones.

    python research/growth_sector_research.py
"""
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import breakout_model as bm  # noqa: E402
import signal_scanner as s  # noqa: E402

UA = {"User-Agent": "StockScanner research admin@example.com", "Accept-Encoding": "identity"}
PERIOD = "10y"
NEAR, WIDE = 0.08, 0.15
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def http_json(url, tries=3):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                return json.loads(r.read())
        except Exception as exc:
            if getattr(exc, "code", None) == 404 or k == tries - 1:
                return None
            time.sleep(2 * (k + 1))


# ------------------------------------------------------------------ prices
symbols = s.get_universe("all")
data = s.load_data(symbols + [s.COIL_MARKET_SYMBOL], period=PERIOD)
spy = s.add_indicators(data.pop(s.COIL_MARKET_SYMBOL))
mkt = s.coil_market_ok_series(spy)
data = {k: v for k, v in data.items() if len(v) >= s.MIN_BARS}
bm.CAND_MAX_DIST = WIDE
dfs = {k: bm.add_features(s.add_indicators(v), spy) for k, v in data.items()}
log(f"prices: {len(dfs)} stocks")

# ------------------------------------------------------------------ sector (Yahoo profile)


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

ret63 = pd.DataFrame({k: d["close"] / d["close"].shift(63) - 1 for k, d in dfs.items()})
above50 = pd.DataFrame({k: (d["close"] > d["ema50"]).astype(float).where(d["ema50"].notna()) for k, d in dfs.items()})
all_med = ret63.median(axis=1)
sec_rel, sec_br = {}, {}
for sec in sorted({v for v in sector.values() if v}):
    cols = [k for k, v in sector.items() if v == sec]
    n_ok = ret63[cols].notna().sum(axis=1)
    sec_rel[sec] = (ret63[cols].median(axis=1) - all_med).where(n_ok >= 8)
    sec_br[sec] = above50[cols].mean(axis=1).where(n_ok >= 8)
    print(f"  {sec:<24} {len(cols):4d} stocks")

# ------------------------------------------------------------------ growth (SEC frames)
FR = "https://data.sec.gov/api/xbrl/frames/us-gaap/{c}/{u}/{p}.json"
REV = ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"]
EPS = ["EarningsPerShareDiluted", "EarningsPerShareBasic"]
years = range(2014, pd.Timestamp.today().year + 1)
jobs = []
for y in years:
    for q in (1, 2, 3, 4):
        jobs += [(c, "USD", f"CY{y}Q{q}") for c in REV] + [(c, "USD-per-shares", f"CY{y}Q{q}") for c in EPS]
    jobs += [(c, "USD", f"CY{y}") for c in REV] + [(c, "USD-per-shares", f"CY{y}") for c in EPS]


def frame(job):
    c, u, p = job
    time.sleep(0.15)
    j = http_json(FR.format(c=c, u=u, p=p))
    if not j:
        return []
    return [(c, p, int(r["cik"]), float(r["val"])) for r in j.get("data", [])]


tick = http_json("https://www.sec.gov/files/company_tickers.json") or {}
cik_of = {}
for r in tick.values():
    cik_of.setdefault(r["ticker"].upper().replace(".", "-"), int(r["cik_str"]))
fund = {}
if cik_of:
    with ThreadPoolExecutor(5) as ex:
        rows = [x for part in ex.map(frame, jobs) for x in part]
    fr = pd.DataFrame(rows, columns=["concept", "period", "cik", "val"])
    log(f"SEC frames: {len(jobs)} requests, {len(fr):,} facts, {fr['cik'].nunique():,} companies")
    fr["kind"] = np.where(fr["concept"].isin(REV), "rev", "eps")
    # revenue: the largest of the revenue concepts (the total); EPS: diluted, else basic
    rev = fr[fr["kind"] == "rev"].groupby(["cik", "period"])["val"].max()
    eps_d = fr[fr["concept"] == "EarningsPerShareDiluted"].groupby(["cik", "period"])["val"].first()
    eps_b = fr[fr["concept"] == "EarningsPerShareBasic"].groupby(["cik", "period"])["val"].first()
    eps = eps_d.combine_first(eps_b)

    def quarterly(series):
        """cik -> DataFrame(end, val, avail) with Q4 = year - Q1..Q3 where Q4 is missing."""
        out = {}
        df = series.reset_index()
        df["annual"] = ~df["period"].str.contains("Q")
        for cik, g in df.groupby("cik"):
            v = dict(zip(g["period"], g["val"]))
            recs = []
            for y in years:
                for q in (1, 2, 3, 4):
                    p = f"CY{y}Q{q}"
                    val = v.get(p)
                    if val is None and q == 4 and f"CY{y}" in v and all(f"CY{y}Q{i}" in v for i in (1, 2, 3)):
                        val = v[f"CY{y}"] - sum(v[f"CY{y}Q{i}"] for i in (1, 2, 3))
                    if val is None:
                        continue
                    end = pd.Timestamp(y, 3 * q, 1) + pd.offsets.MonthEnd(0)
                    recs.append((end, val, end + pd.Timedelta(days=90 if q == 4 else 45)))
            if recs:
                out[cik] = pd.DataFrame(recs, columns=["end", "val", "avail"])
        return out

    rq, eq = quarterly(rev), quarterly(eps)

    def growth(q, is_eps):
        q = q.sort_values("end").reset_index(drop=True)
        prev = q["val"].shift(4)
        same = (q["end"] - q["end"].shift(4)).dt.days.between(350, 380)
        if is_eps:
            yoy = (q["val"] - prev) / prev.abs().clip(lower=0.05)
        else:
            yoy = (q["val"] / prev - 1).where(prev > 0)
        yoy = yoy.where(same).clip(-3, 3)
        acc = yoy - yoy.shift(1).where((q["end"] - q["end"].shift(1)).dt.days.between(80, 100))
        return pd.DataFrame(dict(avail=q["avail"], yoy=yoy, acc=acc, val=q["val"]))

    for sym in dfs:
        cik = cik_of.get(sym)
        if cik is None:
            continue
        parts = {}
        if cik in rq:
            parts["rev"] = growth(rq[cik], False)
        if cik in eq:
            parts["eps"] = growth(eq[cik], True)
        if parts:
            fund[sym] = parts
    log(f"growth data for {len(fund)} of {len(dfs)} stocks")
else:
    log("SEC ticker list unavailable: growth skipped")

# ------------------------------------------------------------------ attach
EXTRA = ["x_rev_yoy", "x_rev_acc", "x_eps_yoy", "x_eps_acc", "x_eps_pos", "x_sec_rel", "x_sec_breadth", "x_vs_sec"]
G_FEATS = EXTRA[:5]
S_FEATS = EXTRA[5:]


def attach(sym, d):
    idx = pd.DataFrame({"t": d.index.astype("datetime64[ns]")})
    for kind in ("rev", "eps"):
        g = fund.get(sym, {}).get(kind)
        if g is None:
            d[f"x_{kind}_yoy"] = d[f"x_{kind}_acc"] = np.nan
            if kind == "eps":
                d["x_eps_pos"] = np.nan
            continue
        g = g.dropna(subset=["val"]).sort_values("avail").rename(columns={"avail": "t"})
        g["t"] = g["t"].astype("datetime64[ns]")
        m = pd.merge_asof(idx, g, on="t", direction="backward", tolerance=pd.Timedelta(days=200))
        d[f"x_{kind}_yoy"] = m["yoy"].to_numpy()
        d[f"x_{kind}_acc"] = m["acc"].to_numpy()
        if kind == "eps":
            d["x_eps_pos"] = (m["val"] > 0).astype(float).where(m["val"].notna()).to_numpy()
    sec = sector.get(sym)
    if sec in sec_rel:
        d["x_sec_rel"] = sec_rel[sec].reindex(d.index).to_numpy()
        d["x_sec_breadth"] = sec_br[sec].reindex(d.index).to_numpy()
        d["x_vs_sec"] = (ret63[sym] - (sec_rel[sec] + all_med)).reindex(d.index).to_numpy()
    else:
        d["x_sec_rel"] = d["x_sec_breadth"] = d["x_vs_sec"] = np.nan
    return d


for k in list(dfs):
    dfs[k] = attach(k, dfs[k])
cov = pd.concat([d[EXTRA] for d in dfs.values()])
print("\nCoverage (share of stock-days with a value):")
for c in EXTRA:
    print(f"  {c:<15} {cov[c].notna().mean():5.0%}")
del cov

# ------------------------------------------------------------------ real trades split by each input
split = max(d.index.max() for d in dfs.values()) - pd.Timedelta(days=365 * bm.HOLDOUT_YEARS)
rows = []
for sym, d in dfs.items():
    d2 = d.copy()
    d2["is_coil"] = d2["is_coil"] & mkt.reindex(d2.index).ffill().fillna(False).astype(bool)
    for t in s.simulate(d2):
        sig = d2.index[d2.index.get_loc(t["entry_date"]) - 1]
        rows.append(dict(sym=sym, sig=sig, kind=t["kind"], r=t["r"], held_out=sig >= split,
                         dist=d2.at[sig, "dist_to_res"], cand=bool(d2.at[sig, "cand"]),
                         **d2.loc[sig, EXTRA].to_dict()))
tr = pd.DataFrame(rows)
log(f"trades: {len(tr):,}")


def stat(g):
    if len(g) < 30:
        return f"{len(g):5d} tr  (too few)"
    a = g["r"].to_numpy()
    w, lo_ = a[a > 0].sum(), abs(a[a < 0].sum())
    return f"{len(a):5d} tr  win {(a > 0).mean():4.0%}  avg {a.mean():+.2f}R  PF {w / lo_ if lo_ else np.nan:4.2f}"


GROUPS = {
    "revenue growth (vs a year earlier)": [
        ("shrinking", lambda t: t["x_rev_yoy"] < 0),
        ("0-15%", lambda t: t["x_rev_yoy"].between(0, 0.15)),
        ("15-30%", lambda t: t["x_rev_yoy"].between(0.15, 0.30)),
        ("> 30%", lambda t: t["x_rev_yoy"] > 0.30),
        ("accelerating > 5 pts", lambda t: t["x_rev_acc"] > 0.05),
        ("decelerating > 5 pts", lambda t: t["x_rev_acc"] < -0.05),
        ("no revenue data", lambda t: t["x_rev_yoy"].isna()),
    ],
    "EPS": [
        ("losing money", lambda t: t["x_eps_pos"] == 0),
        ("EPS down vs a year earlier", lambda t: t["x_eps_yoy"] < 0),
        ("EPS up 0-25%", lambda t: t["x_eps_yoy"].between(0, 0.25)),
        ("EPS up > 25%", lambda t: t["x_eps_yoy"] > 0.25),
        ("EPS growth accelerating", lambda t: t["x_eps_acc"] > 0.10),
        ("EPS > 25% and revenue > 15%", lambda t: (t["x_eps_yoy"] > 0.25) & (t["x_rev_yoy"] > 0.15)),
    ],
    "sector": [
        ("sector beating market by > 3%", lambda t: t["x_sec_rel"] > 0.03),
        ("sector within 3%", lambda t: t["x_sec_rel"].between(-0.03, 0.03)),
        ("sector lagging by > 3%", lambda t: t["x_sec_rel"] < -0.03),
        ("> 60% of sector above 50-day", lambda t: t["x_sec_breadth"] > 0.60),
        ("< 40% of sector above 50-day", lambda t: t["x_sec_breadth"] < 0.40),
        ("stock beating its sector by > 10%", lambda t: t["x_vs_sec"] > 0.10),
        ("stock lagging its sector", lambda t: t["x_vs_sec"] < 0),
        ("no sector", lambda t: t["x_sec_rel"].isna()),
    ],
}
for kind in ("trend", "coil"):
    k = tr[tr["kind"] == kind]
    print(f"\n===== {kind.upper()}: all years {stat(k)} | last 3 years {stat(k[k['held_out']])}")
    for gname, items in GROUPS.items():
        print(f"  -- {gname}")
        for lab, f in items:
            m = f(k).fillna(False).astype(bool)
            print(f"    {lab:<36} all: {stat(k[m]):<44} last 3y: {stat(k[m & k['held_out']])}")

# ------------------------------------------------------------------ odds model
log("odds model ...")
parts = []
for sym, d in dfs.items():
    d = bm.add_labels(d)
    sel = d[d["cand"] & d["y_fill"].notna()]
    if len(sel):
        x = sel[bm.FEATURES + EXTRA + ["y_fill", "y_win", "y_r"]].copy()
        x["sym"] = sym
        parts.append(x)
ds = pd.concat(parts)
ds["x_fund_missing"] = ds["x_rev_yoy"].isna().astype(float)
med = ds.loc[ds.index < split, EXTRA].median()
ds[EXTRA] = ds[EXTRA].fillna(med)
train_rows = ds[ds.index < split]
test_rows = ds[ds.index >= split].reset_index()
test_rows = test_rows.rename(columns={test_rows.columns[0]: "date"})
near_tr = train_rows[train_rows["f_dist"] <= NEAR]
near_te = test_rows["f_dist"] <= NEAR
print(f"\nCandidates: {len(ds):,} days within {WIDE:.0%} of the high ({(ds['f_dist'] <= NEAR).mean():.0%} within {NEAR:.0%}); "
      f"trained before {split.date()}, tested after")

base = list(bm.FEATURES)
SETS = {
    "current inputs": [],
    "+ growth": G_FEATS + ["x_fund_missing"],
    "+ sector": S_FEATS,
    "+ growth + sector": EXTRA + ["x_fund_missing"],
}


def aucs(te, p):
    f = (te["y_fill"] == 1).to_numpy()
    return (bm._auc(te["y_fill"], p["p_fill"]),
            bm._auc(te.loc[f, "y_win"], p["p_win"].to_numpy()[f]))


print(f"\n  {'inputs':<20}{'trained on':>12}{'all 0-15%':>22}{'only 0-8%':>22}{'8-15% only':>22}")
print(f"  {'':<20}{'':>12}{'breakout / +2R AUC':>22}{'breakout / +2R AUC':>22}{'breakout / +2R AUC':>22}")
models = {}
for name, extra in SETS.items():
    bm.FEATURES = base + extra
    for lab, rows_ in (("0-8%", near_tr), ("0-15%", train_rows)):
        m = bm.fit(rows_)
        p = bm.predict(m, test_rows)
        a_all = aucs(test_rows, p)
        a_near = aucs(test_rows[near_te].reset_index(drop=True), p[near_te.to_numpy()].reset_index(drop=True))
        a_far = aucs(test_rows[~near_te].reset_index(drop=True), p[~near_te.to_numpy()].reset_index(drop=True))
        txt = "  ".join(f"{a:.3f} / {b:.3f}" for a, b in (a_all, a_near, a_far))
        print(f"  {name:<20}{lab:>12}    {txt}")
        models[(name, lab)] = m
bm.FEATURES = base

# calibration of the wide model in the 8-15% band (raw, before the holdout mapping)
bm.FEATURES = base
p_wide = bm.predict(models[("current inputs", "0-15%")], test_rows)
far = test_rows[~near_te].copy()
far["p"] = p_wide["p_fill"].to_numpy()[~near_te.to_numpy()]
print("\n8-15% under the high, current inputs trained on 0-15%: predicted vs real breakout rate")
for q, g in far.groupby(pd.qcut(far["p"].rank(method="first"), 5, labels=False)):
    print(f"  fifth {q + 1}: predicted {g['p'].mean():5.1%}  real {g['y_fill'].mean():5.1%}  ({len(g):,} days)")

# ------------------------------------------------------------------ do the odds rank real trades?
log("ranking real held-out trades ...")
ho = tr[tr["held_out"] & tr["cand"]].copy()
key = pd.DataFrame({"sym": test_rows["sym"], "sig": test_rows["date"]})
for name in SETS:
    bm.FEATURES = base + SETS[name]
    pp = bm.predict(models[(name, "0-15%")], test_rows)
    key[f"pf|{name}"] = pp["p_fill"].to_numpy()
    key[f"pw|{name}"] = pp["p_win"].to_numpy()
bm.FEATURES = base
ho = ho.merge(key, on=["sym", "sig"], how="left")
for kind, band, lab in (("trend", (0, NEAR), "TREND 0-8% under the high"),
                        ("trend", (NEAR, WIDE), "TREND 8-15% under the high (no odds today)"),
                        ("coil", (0, WIDE), "COIL")):
    k = ho[(ho["kind"] == kind) & (ho["dist"] > band[0]) & (ho["dist"] <= band[1])]
    print(f"\n===== {lab}: {stat(k)}")
    if len(k) < 150:
        continue
    for name in SETS:
        for col, cl in (("pf", "breakout odds"), ("pw", "+2R odds")):
            c = f"{col}|{name}"
            if k[c].isna().all():
                continue
            grp = pd.qcut(k[c].rank(method="first"), 3, labels=["low", "mid", "high"])
            txt = " | ".join(f"{n}: {stat(g)}" for n, g in k.groupby(grp, observed=True))
            print(f"  {name:<18} by {cl:<14} {txt}")

# what drives the odds with everything in
bm.FEATURES = base + EXTRA + ["x_fund_missing"]
m = models[("+ growth + sector", "0-15%")]
print("\nWeights, + growth + sector model (standardised; + raises the odds):")
for f_, wf, ww in sorted(zip(bm.FEATURES, m["w_fill"][1:], m["w_win"][1:]), key=lambda x: -abs(x[2])):
    print(f"  {f_:<15} breakout {wf:+.2f}   +2R {ww:+.2f}")
bm.FEATURES = base
log("done")
