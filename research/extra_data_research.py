"""
Do earnings, market breadth, short interest or insider buying improve the scanner?

1. Downloads 10 years of daily prices for the whole liquid US market (as the scanner does).
2. Adds, as known on each day (no look-ahead):
     earnings  : sessions to the next / since the last report, last EPS surprise   (Yahoo)
     breadth   : % of the universe above its 50-day average, net new 60-day highs  (from the prices)
     short int.: days to cover and its change, usable ~12 days after settlement     (FINRA API)
     insiders  : open-market purchases (Form 4, code P) by filing date, last 90 days (SEC data sets)
3. Splits real TREND and COIL trades (signal_scanner.simulate, real exits) by each one.
4. Refits the breakout odds model with and without the new inputs on data before the last 3 years
   and compares accuracy (AUC) on those 3 held-out years.

    python research/extra_data_research.py
"""
import io
import json
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import breakout_model as bm  # noqa: E402
import signal_scanner as s  # noqa: E402

UA = {"User-Agent": "StockScanner research admin@example.com"}
PERIOD = "10y"
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def http(url, data=None, headers=None, timeout=120, tries=3):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers={**UA, **(headers or {})})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as exc:
            if k == tries - 1 or getattr(exc, "code", None) == 404 or isinstance(exc, OSError) and "404" in str(exc):
                raise
            time.sleep(3 * (k + 1))


# ------------------------------------------------------------------ prices
symbols = s.get_universe("all")
data = s.load_data(symbols + [s.COIL_MARKET_SYMBOL], period=PERIOD)
spy = s.add_indicators(data.pop(s.COIL_MARKET_SYMBOL))
mkt = s.coil_market_ok_series(spy)
data = {k: v for k, v in data.items() if len(v) >= s.MIN_BARS}
log(f"prices: {len(data)} stocks")
dfs = {k: bm.add_features(s.add_indicators(v), spy) for k, v in data.items()}

# ------------------------------------------------------------------ breadth
above = pd.DataFrame({k: (d["close"] > d["ema50"]).astype(float).where(d["ema50"].notna()) for k, d in dfs.items()})
hi = pd.DataFrame({k: (d["close"] >= d["high"].rolling(60).max().shift(1)).astype(float) for k, d in dfs.items()})
lo = pd.DataFrame({k: (d["close"] <= d["low"].rolling(60).min().shift(1)).astype(float) for k, d in dfs.items()})
count = above.notna().sum(axis=1)
breadth = pd.DataFrame({
    "x_breadth50": above.mean(axis=1),
    "x_nhnl": (hi.sum(axis=1) - lo.sum(axis=1)) / count.replace(0, np.nan),
})
breadth["x_breadth_chg"] = breadth["x_breadth50"] - breadth["x_breadth50"].shift(10)
breadth = breadth[count >= 0.5 * count.max()]  # only days when most of the universe has data
log("breadth: done")

# ------------------------------------------------------------------ earnings (Yahoo)
def earnings_for(sym):
    import yfinance as yf
    for k in range(3):
        try:
            e = yf.Ticker(sym).get_earnings_dates(limit=60)
            if e is None or e.empty:
                return sym, None
            e = e.reset_index()
            e.columns = ["when", "est", "rep", "surprise"][:len(e.columns)]
            return sym, e
        except Exception:
            time.sleep(2 * (k + 1))
    return sym, None


with ThreadPoolExecutor(8) as ex:
    earn = {sym: e for sym, e in ex.map(earnings_for, list(dfs)) if e is not None}
log(f"earnings: {len(earn)} of {len(dfs)} stocks have dates")

# ------------------------------------------------------------------ short interest (FINRA)
FINRA = "https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest"
FIELDS = ["symbolCode", "settlementDate", "currentShortPositionQuantity", "changePercent"]


def finra_batch(syms):
    rows, off = [], 0
    while True:
        body = json.dumps({"limit": 5000, "offset": off, "fields": FIELDS,
                           "domainFilters": [{"fieldName": "symbolCode", "values": syms}]}).encode()
        raw = http(FINRA, data=body, headers={"Content-Type": "application/json", "Accept": "application/json"})
        part = json.loads(raw) if raw.strip() else []
        rows += part
        if len(part) < 5000:
            return rows
        off += 5000


def finra_one(sym):
    body = json.dumps({"limit": 1000, "fields": FIELDS, "compareFilters": [
        {"compareType": "equal", "fieldName": "symbolCode", "fieldValue": sym}]}).encode()
    try:
        raw = http(FINRA, data=body, headers={"Content-Type": "application/json", "Accept": "application/json"})
        return json.loads(raw) if raw.strip() else []
    except Exception:
        return []


si_rows = []
fin_syms = [k.replace("-", ".") for k in dfs]
try:
    si_rows = finra_batch(fin_syms[:50])
except Exception as exc:
    log(f"  FINRA batch query not accepted ({exc!r}); querying one stock at a time")
if si_rows:
    for i in range(50, len(fin_syms), 50):
        try:
            si_rows += finra_batch(fin_syms[i:i + 50])
        except Exception as exc:
            log(f"  FINRA batch {i} failed: {exc!r}")
else:
    with ThreadPoolExecutor(4) as ex:
        for part in ex.map(finra_one, fin_syms):
            si_rows += part
si = pd.DataFrame(si_rows)
if len(si):
    si["sym"] = si["symbolCode"].str.replace(".", "-", regex=False)
    si["settle"] = pd.to_datetime(si["settlementDate"])
    si["avail"] = si["settle"] + pd.Timedelta(days=12)  # FINRA publishes ~7 business days later
    si = si.sort_values("avail")
log(f"short interest: {len(si):,} rows, {si['sym'].nunique() if len(si) else 0} stocks, "
    f"from {si['settle'].min().date() if len(si) else '-'}")

# ------------------------------------------------------------------ insider purchases (SEC)
ins_parts = []
start = pd.Timestamp.today().year - 11
for y in range(start, pd.Timestamp.today().year + 1):
    for q in range(1, 5):
        url = f"https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{y}q{q}_form345.zip"
        try:
            z = zipfile.ZipFile(io.BytesIO(http(url, timeout=180, tries=2)))
        except Exception:
            continue
        sub = pd.read_csv(z.open("SUBMISSION.tsv"), sep="\t", dtype=str,
                          usecols=["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERTRADINGSYMBOL"])
        tr = pd.read_csv(z.open("NONDERIV_TRANS.tsv"), sep="\t", dtype=str,
                         usecols=["ACCESSION_NUMBER", "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE",
                                  "TRANS_ACQUIRED_DISP_CD"])
        own = pd.read_csv(z.open("REPORTINGOWNER.tsv"), sep="\t", dtype=str, usecols=["ACCESSION_NUMBER", "RPTOWNERCIK"])
        tr = tr[(tr["TRANS_CODE"] == "P") & (tr["TRANS_ACQUIRED_DISP_CD"] == "A")]
        tr["value"] = pd.to_numeric(tr["TRANS_SHARES"], errors="coerce") * pd.to_numeric(tr["TRANS_PRICEPERSHARE"], errors="coerce")
        tr = tr.groupby("ACCESSION_NUMBER", as_index=False)["value"].sum()
        m = tr.merge(sub[sub["DOCUMENT_TYPE"].isin(["4", "4/A"])], on="ACCESSION_NUMBER") \
              .merge(own.drop_duplicates("ACCESSION_NUMBER"), on="ACCESSION_NUMBER")
        ins_parts.append(m[["ISSUERTRADINGSYMBOL", "FILING_DATE", "RPTOWNERCIK", "value"]])
ins = pd.concat(ins_parts) if ins_parts else pd.DataFrame(columns=["ISSUERTRADINGSYMBOL", "FILING_DATE", "RPTOWNERCIK", "value"])
ins["sym"] = ins["ISSUERTRADINGSYMBOL"].str.upper().str.strip().str.replace(".", "-", regex=False)
ins["filed"] = pd.to_datetime(ins["FILING_DATE"], errors="coerce", format="mixed")
ins = ins.dropna(subset=["filed"])
ins = ins[ins["sym"].isin(dfs.keys())]
log(f"insider purchases: {len(ins):,} filings in {ins['sym'].nunique()} stocks, "
    f"{len(ins_parts)} quarterly files")
ins_by = {k: g for k, g in ins.groupby("sym")}
si_by = {k: g for k, g in si.groupby("sym")} if len(si) else {}

# ------------------------------------------------------------------ attach features
EXTRA = ["x_earn_next", "x_earn_soon", "x_earn_since", "x_surprise", "x_breadth50", "x_nhnl", "x_breadth_chg",
         "x_dtc", "x_si_chg", "x_ins_buyers", "x_ins_logval"]


def attach(sym, d):
    idx = d.index.astype("datetime64[ns]")
    n = len(d)
    # earnings
    nxt = np.full(n, np.nan)
    since = np.full(n, np.nan)
    surp = np.full(n, np.nan)
    e = earn.get(sym)
    if e is not None:
        when = pd.to_datetime(e["when"], utc=True).dt.tz_convert("America/New_York")
        after_close = when.dt.hour >= 16
        day = when.dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
        pos = np.searchsorted(idx.values, day.values)              # first session >= report day
        pos = np.where(after_close, np.searchsorted(idx.values, day.values, side="right"), pos)  # next session
        ev = pd.DataFrame(dict(pos=pos, surprise=pd.to_numeric(e.get("surprise"), errors="coerce"))).sort_values("pos")
        ev = ev.drop_duplicates("pos", keep="last")
        p = ev["pos"].to_numpy()
        ii = np.arange(n)
        k_next = np.searchsorted(p, ii, side="right")               # first event after today
        has_next = k_next < len(p)
        nxt[has_next] = p[k_next[has_next]] - ii[has_next]
        k_last = k_next - 1
        has_last = k_last >= 0
        since[has_last] = ii[has_last] - p[k_last[has_last]]
        surp[has_last] = ev["surprise"].to_numpy()[k_last[has_last]]
    d["x_earn_next"] = nxt
    d["x_earn_soon"] = ((nxt >= 1) & (nxt <= 12)).astype(float)
    d["x_earn_since"] = since
    d["x_surprise"] = surp
    # breadth
    b = breadth.reindex(idx)
    for c in ("x_breadth50", "x_nhnl", "x_breadth_chg"):
        d[c] = b[c].to_numpy()
    # short interest, as of publication
    g = si_by.get(sym)
    if g is not None:
        g = g[["avail", "currentShortPositionQuantity", "changePercent"]].copy()
        g["avail"] = g["avail"].astype("datetime64[ns]")
        g["currentShortPositionQuantity"] = pd.to_numeric(g["currentShortPositionQuantity"], errors="coerce")
        g["changePercent"] = pd.to_numeric(g["changePercent"], errors="coerce")
        m = pd.merge_asof(pd.DataFrame({"t": idx}), g.rename(columns={"avail": "t"}), on="t", direction="backward",
                          tolerance=pd.Timedelta(days=45))
        d["x_dtc"] = m["currentShortPositionQuantity"].to_numpy() / d["vol_avg20"].to_numpy()
        d["x_si_chg"] = m["changePercent"].to_numpy()
    else:
        d["x_dtc"] = np.nan
        d["x_si_chg"] = np.nan
    # insider purchases in the last 90 calendar days, by filing date
    g = ins_by.get(sym)
    buyers = np.zeros(n)
    val = np.zeros(n)
    if g is not None:
        g = g.sort_values("filed")
        ft = g["filed"].astype("datetime64[ns]").to_numpy()
        hi_i = np.searchsorted(ft, idx.values, side="right")
        lo_i = np.searchsorted(ft, (idx - pd.Timedelta(days=90)).values, side="right")
        owners, vals = g["RPTOWNERCIK"].to_numpy(), g["value"].fillna(0).to_numpy()
        for i in np.flatnonzero(hi_i > lo_i):
            buyers[i] = len(set(owners[lo_i[i]:hi_i[i]]))
            val[i] = vals[lo_i[i]:hi_i[i]].sum()
    d["x_ins_buyers"] = buyers
    d["x_ins_logval"] = np.log1p(val)
    return d


for k in list(dfs):
    dfs[k] = attach(k, dfs[k])
log("features attached")

cov = pd.concat([d[EXTRA] for d in dfs.values()])
print("\nCoverage (share of stock-days with a value):")
for c in EXTRA:
    print(f"  {c:<15} {cov[c].notna().mean():5.0%}")

# ------------------------------------------------------------------ trades split by each source
split = max(d.index.max() for d in dfs.values()) - pd.Timedelta(days=365 * bm.HOLDOUT_YEARS)
rows = []
for sym, d in dfs.items():
    d2 = d.copy()
    d2["is_coil"] = d2["is_coil"] & mkt.reindex(d2.index).ffill().fillna(False).astype(bool)
    for t in s.simulate(d2):
        i0 = d2.index.get_loc(t["entry_date"])
        sig = d2.index[i0 - 1]
        rows.append(dict(kind=t["kind"], r=t["r"], held_out=sig >= split, **d2.loc[sig, EXTRA].to_dict()))
tr = pd.DataFrame(rows)
log(f"trades: {len(tr):,}")


def stat(g):
    if len(g) < 30:
        return f"{len(g):5d} tr  (too few)"
    a = g["r"].to_numpy()
    w, lo_ = a[a > 0].sum(), abs(a[a < 0].sum())
    return f"{len(a):5d} tr  win {(a > 0).mean():4.0%}  avg {a.mean():+.2f}R  PF {w / lo_ if lo_ else np.nan:4.2f}"


GROUPS = {
    "earnings": [
        ("report in next 1-12 sessions", lambda t: t["x_earn_soon"] == 1),
        ("no report in next 12 sessions", lambda t: (t["x_earn_soon"] == 0) & t["x_earn_next"].notna()),
        ("reported <=20 sessions ago, beat >5%", lambda t: (t["x_earn_since"] <= 20) & (t["x_surprise"] > 5)),
        ("reported <=20 sessions ago, missed", lambda t: (t["x_earn_since"] <= 20) & (t["x_surprise"] < 0)),
        ("no earnings data", lambda t: t["x_earn_next"].isna() & t["x_earn_since"].isna()),
    ],
    "breadth": [
        ("< 40% of stocks above 50-day", lambda t: t["x_breadth50"] < 0.40),
        ("40-60%", lambda t: t["x_breadth50"].between(0.40, 0.60)),
        ("> 60%", lambda t: t["x_breadth50"] > 0.60),
        ("breadth rising (10 days)", lambda t: t["x_breadth_chg"] > 0.05),
        ("breadth falling (10 days)", lambda t: t["x_breadth_chg"] < -0.05),
    ],
    "short interest": [
        ("days to cover < 2", lambda t: t["x_dtc"] < 2),
        ("days to cover 2-5", lambda t: t["x_dtc"].between(2, 5)),
        ("days to cover > 5", lambda t: t["x_dtc"] > 5),
        ("short interest up > 10%", lambda t: t["x_si_chg"] > 10),
        ("short interest down > 10%", lambda t: t["x_si_chg"] < -10),
        ("no short data", lambda t: t["x_dtc"].isna()),
    ],
    "insider buying (90 days)": [
        ("none", lambda t: t["x_ins_buyers"] == 0),
        ("1 insider bought", lambda t: t["x_ins_buyers"] == 1),
        ("2+ insiders bought", lambda t: t["x_ins_buyers"] >= 2),
    ],
}
for kind in ("trend", "coil"):
    k = tr[tr["kind"] == kind]
    print(f"\n===== {kind.upper()}: all years {stat(k)} | last 3 years {stat(k[k['held_out']])}")
    for gname, items in GROUPS.items():
        print(f"  -- {gname}")
        for lab, f in items:
            m = f(k).fillna(False).astype(bool)
            print(f"    {lab:<38} all: {stat(k[m]):<44} last 3y: {stat(k[m & k['held_out']])}")

# ------------------------------------------------------------------ odds model with / without
log("odds model comparison ...")
FILL = {"x_earn_next": 99.0, "x_earn_since": 99.0, "x_surprise": 0.0, "x_dtc": np.nan, "x_si_chg": 0.0}
parts = []
for sym, d in dfs.items():
    d = bm.add_labels(d)
    sel = d[d["cand"] & d["y_fill"].notna()]
    if len(sel):
        parts.append(sel[bm.FEATURES + EXTRA + ["y_fill", "y_win", "y_r"]])
ds = pd.concat(parts)
for c, v in FILL.items():
    ds[c] = ds[c].fillna(ds[c].median() if np.isnan(v) else v)
ds[EXTRA] = ds[EXTRA].fillna(ds[EXTRA].median())
train_rows, test_rows = ds[ds.index < split], ds[ds.index >= split].reset_index(drop=True)

base_features = list(bm.FEATURES)
SETS = {
    "current model": [],
    "+ earnings": ["x_earn_next", "x_earn_soon", "x_earn_since", "x_surprise"],
    "+ breadth": ["x_breadth50", "x_nhnl", "x_breadth_chg"],
    "+ short interest": ["x_dtc", "x_si_chg"],
    "+ insider buying": ["x_ins_buyers", "x_ins_logval"],
    "+ all four": EXTRA,
}
print(f"\nOdds model, trained before {split.date()}, tested after ({len(test_rows):,} candidate days):")
print(f"  {'inputs':<20}{'breakout AUC':>14}{'+2R AUC':>10}{'top-third avg R':>18}")
for name, extra in SETS.items():
    bm.FEATURES = base_features + extra
    m = bm.fit(train_rows)
    p = bm.predict(m, test_rows)
    filled = test_rows["y_fill"] == 1
    top = test_rows[p["p_fill"] >= p["p_fill"].quantile(2 / 3)]
    print(f"  {name:<20}{bm._auc(test_rows['y_fill'], p['p_fill']):>14.3f}"
          f"{bm._auc(test_rows.loc[filled, 'y_win'], p.loc[filled, 'p_win']):>10.3f}{top['y_r'].mean():>+18.3f}")
bm.FEATURES = base_features
log("done")
