"""
Which REVERSAL alerts make the most money per trade?

Takes every REVERSAL signal the scanner would have sent over 10 years (either rule, only while SPY is
not in an uptrend), enters at the next open (skipped above the buy limit), and checks:
  1. filters: relative strength, the market turning, the reversal day, volume dry-up, pullback depth,
     earnings, short interest
  2. exit variants: partial profit, earlier or looser trailing, fixed targets
  3. a small model trained only on reversal outcomes (before the holdout), ranked on the last 3 years
A change is only worth keeping if it helps in both 2016-2023 and the last 3 years.

    python research/reversal_filter_research.py
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import breakout_model as bm  # noqa: E402
import signal_scanner as s  # noqa: E402

T0 = time.time()
UA = {"User-Agent": "StockScanner research admin@example.com"}
SLIP = s.SLIPPAGE_BPS / 10000.0


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


symbols = s.get_universe("all")
data = s.load_data(symbols + [s.COIL_MARKET_SYMBOL, "^VIX"], period="10y")
spy = s.add_indicators(data.pop(s.COIL_MARKET_SYMBOL))
vix = data.pop("^VIX", None)
mkt = s.coil_market_ok_series(spy)
split = spy.index.max() - pd.Timedelta(days=365 * bm.HOLDOUT_YEARS)
log(f"{len(data)} symbols loaded, holdout from {split.date()}")

spy_c = spy["close"]
spy_feat = pd.DataFrame({
    "spy_ret63": spy_c / spy_c.shift(63) - 1,
    "spy_dd60": 1 - spy_c / spy["high"].rolling(60).max(),
    "spy_above10": (spy_c > spy_c.rolling(10).mean()).astype(float),
    "spy_above20": (spy_c > spy["ema20"]).astype(float),
    "spy_up5": (spy_c > spy_c.shift(5)).astype(float),
})
if vix is not None and len(vix):
    vc = vix["close"].reindex(spy.index).ffill()
    spy_feat["vix"] = vc
    spy_feat["vix_off_peak"] = 1 - vc / vc.rolling(15).max()       # how far VIX has fallen from its 15-day peak
else:
    spy_feat["vix"] = np.nan
    spy_feat["vix_off_peak"] = np.nan


# ------------------------------------------------------------------ trades
EXITS = {
    # name: (trail_after_r, trail_atr, half_at_r, target_r)
    "A current: trail 4 ATR after +1R": (1.0, 4.0, None, None),
    "B sell half at +1R, rest to breakeven + trail": (1.0, 4.0, 1.0, None),
    "C trail 4 ATR from +0.5R": (0.5, 4.0, None, None),
    "D trail 3 ATR after +1R": (1.0, 3.0, None, None),
    "E trail 5 ATR after +1R": (1.0, 5.0, None, None),
    "F trail 4 ATR from the start": (0.0, 4.0, None, None),
    "G fixed target +3R (no trail)": (99.0, 4.0, None, 3.0),
    "H sell half at +2R, rest trail": (1.0, 4.0, 2.0, None),
}


def sim(o, h, lo, c, atr, i, entry, stop, risk, trail_after, trail_atr, half_at, target):
    """One trade from bar i (entry at the open of bar i). Returns (R, days, max_R)."""
    stp, hi, armed, half_done, banked, mx = stop, entry, False, False, 0.0, 0.0
    n = len(o)
    for j in range(i, n):
        if lo[j] <= stp:
            px = min(o[j], stp) * (1 - SLIP) if j > i else stp * (1 - SLIP)
            rest = 0.5 if half_done else 1.0
            return banked + rest * (px - entry) / risk, j - i, mx
        if target is not None and h[j] >= entry + target * risk:
            px = max(o[j], entry + target * risk) * (1 - SLIP)
            return (px - entry) / risk, j - i, max(mx, target)
        if half_at is not None and not half_done and h[j] >= entry + half_at * risk:
            half_done = True
            banked = 0.5 * half_at
            stp = max(stp, entry)
        if j - i >= s.MAX_HOLD_DAYS:
            rest = 0.5 if half_done else 1.0
            return banked + rest * (c[j] * (1 - SLIP) - entry) / risk, j - i, mx
        hi = max(hi, h[j])
        mx = max(mx, (hi - entry) / risk)
        if not armed and hi >= entry + trail_after * risk:
            armed = True
        if armed:
            stp = max(stp, hi - trail_atr * atr[j])
    return None


rows = []
for sym, raw in data.items():
    if len(raw) < s.MIN_BARS:
        continue
    d = s.add_indicators(raw)
    sig = ((d["rev_reclaim"] | d["rev_higher_low"]) & d["liquid"] & d["score"].notna()).fillna(False)
    weak = ~mkt.reindex(d.index).fillna(False).astype(bool)
    sig &= weak
    if not sig.any():
        continue
    o, h, lo, c, atr = (d[k].to_numpy() for k in ("open", "high", "low", "close", "atr"))
    vol = d["volume"]
    feat = pd.DataFrame(index=d.index)
    feat["ret63"] = d["close"] / d["close"].shift(63) - 1
    feat["dd60"] = 1 - d["close"] / d["high"].rolling(60).max()
    feat["close_loc"] = ((d["close"] - d["low"]) / (d["high"] - d["low"])).clip(0, 1)
    feat["day_atr"] = (d["close"] - d["close"].shift(1)) / d["atr"]
    feat["vol_r"] = vol / vol.rolling(20).mean().shift(1)
    feat["dryup"] = vol.shift(1).rolling(10).mean() / vol.shift(11).rolling(50).mean()
    feat["above200"] = (d["close"] > d["ema200"]).astype(float)
    feat["adx"] = d["adx"]
    feat["rsi"] = d["rsi"]
    feat["stop_pct"] = (d["close"] - d["rev_stop"]) / d["close"]
    feat["vol_avg20"] = vol.rolling(20).mean()
    sg, stp_s = sig.to_numpy(), d["rev_stop"].to_numpy()
    reclaim = d["rev_reclaim"].to_numpy()
    busy_until = -1
    for p in np.flatnonzero(sg):
        i = p + 1
        if i >= len(d) or p < busy_until:
            continue
        limit = c[p] + s.MAX_CHASE_ATR * atr[p]
        if not (stp_s[p] < o[i] <= limit):
            continue
        entry = o[i] * (1 + SLIP)
        risk = entry - stp_s[p]
        if risk <= 0:
            continue
        rec = dict(sym=sym, sig=d.index[p], rule="reclaim" if reclaim[p] else "higher_low")
        done = True
        for name, (ta, tm, half, tgt) in EXITS.items():
            res = sim(o, h, lo, c, atr, i, entry, stp_s[p], risk, ta, tm, half, tgt)
            if res is None:
                done = False
                break
            rec[name] = res[0]
            if name.startswith("A"):
                rec["days"], rec["max_r"] = res[1], res[2]
                busy_until = i + res[1]
        if not done:
            continue
        rec.update({k: float(v) for k, v in feat.iloc[p].items()})
        rows.append(rec)
tr = pd.DataFrame(rows)
tr["recent"] = tr["sig"] >= split
sf = spy_feat.reindex(pd.DatetimeIndex(tr["sig"])).reset_index(drop=True)
tr = pd.concat([tr.reset_index(drop=True), sf], axis=1)
tr["rs63"] = tr["ret63"] - tr["spy_ret63"]
tr["held_up"] = tr["spy_dd60"] - tr["dd60"]          # positive: the stock is less far off its high than SPY
log(f"{len(tr):,} reversal trades in weak markets ({tr['recent'].sum():,} in the last 3 years)")


# ------------------------------------------------------------------ earnings and short interest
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


syms = sorted(tr["sym"].unique())
earn = {}  # follow-up run: earnings skipped (no consistent effect in the first run)
log(f"earnings dates for {len(earn)} of {len(syms)} stocks")

FINRA = "https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest"
FIELDS = ["symbolCode", "settlementDate", "currentShortPositionQuantity"]


def finra_batch(batch):
    out, off = [], 0
    while True:
        body = json.dumps({"limit": 5000, "offset": off, "fields": FIELDS,
                           "domainFilters": [{"fieldName": "symbolCode", "values": batch}]}).encode()
        for k in range(3):
            try:
                req = urllib.request.Request(FINRA, data=body, headers={
                    **UA, "Content-Type": "application/json", "Accept": "application/json"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    raw = r.read()
                break
            except Exception:
                if k == 2:
                    return out
                time.sleep(3 * (k + 1))
        part = json.loads(raw) if raw.strip() else []
        out += part
        if len(part) < 5000:
            return out
        off += 5000


fin = [k.replace("-", ".") for k in syms]
si_rows = []
for i in range(0, len(fin), 50):
    si_rows += finra_batch(fin[i:i + 50])
si = pd.DataFrame(si_rows)
log(f"short interest rows: {len(si):,}")

earn_soon, recent_miss, dtc = [], [], []
si_by = {}
if len(si):
    si["sym"] = si["symbolCode"].str.replace(".", "-", regex=False)
    si["avail"] = pd.to_datetime(si["settlementDate"]) + pd.Timedelta(days=12)
    si["q"] = pd.to_numeric(si["currentShortPositionQuantity"], errors="coerce")
    si_by = {k: g.sort_values("avail") for k, g in si.groupby("sym")}
cal = spy.index
ev = {}
for k, e in earn.items():
    when = pd.to_datetime(e["when"], utc=True).dt.tz_convert("America/New_York")
    day = when.dt.tz_localize(None).dt.normalize()
    day = day.where(when.dt.hour < 16, day + pd.offsets.BDay(1))
    sp = pd.to_numeric(e["surprise"], errors="coerce") if "surprise" in e else pd.Series(np.nan, index=e.index)
    x = pd.DataFrame({"pos": cal.searchsorted(day.astype("datetime64[ns]").values), "sp": sp.to_numpy()}).sort_values("pos")
    ev[k] = (x["pos"].to_numpy(), x["sp"].to_numpy())
for r in tr.itertuples():
    t = pd.Timestamp(r.sig)
    ti = cal.searchsorted(t)
    soon, miss = np.nan, np.nan
    if r.sym in ev:
        pos, sp = ev[r.sym]
        k = np.searchsorted(pos, ti, side="right")
        soon = float(k < len(pos) and 1 <= pos[k] - ti <= 12)
        miss = float(k > 0 and ti - pos[k - 1] <= 20 and sp[k - 1] < 0)
    earn_soon.append(soon)
    recent_miss.append(miss)
    g = si_by.get(r.sym)
    v = np.nan
    if g is not None:
        a_ = g["avail"].to_numpy()
        j = np.searchsorted(a_, np.datetime64(t), side="right") - 1
        if j >= 0 and a_[j] > np.datetime64(t - pd.Timedelta(days=45)) and r.vol_avg20 > 0:
            v = g["q"].iloc[j] / r.vol_avg20
    dtc.append(v)
tr["earn_soon"], tr["recent_miss"], tr["dtc"] = earn_soon, recent_miss, dtc
log(f"coverage: earnings {tr['earn_soon'].notna().mean():.0%}, short interest {tr['dtc'].notna().mean():.0%}")


# ------------------------------------------------------------------ reporting
BASE = "A current: trail 4 ATR after +1R"


def stat(g, col=BASE):
    if len(g) < 40:
        return f"{len(g):5,} tr  (too few)"
    a = g[col].to_numpy()
    w, l_ = a[a > 0].sum(), -a[a < 0].sum()
    return f"{len(a):5,} tr  win {(a > 0).mean():4.0%}  avg {a.mean():+.2f}R  PF {w / l_ if l_ else np.nan:4.2f}"


old, new = tr[~tr["recent"]], tr[tr["recent"]]
print(f"\nREVERSAL trades in weak markets. 2016-2023: {len(old):,}  last 3 years: {len(new):,}\n")
print(f"{'':52}{'2016-2023':<46}last 3 years")
print(f"{'All reversal trades':52}{stat(old):<46}{stat(new)}")
for rule in ("reclaim", "higher_low"):
    print(f"{'  rule: ' + rule:52}{stat(old[old.rule == rule]):<46}{stat(new[new.rule == rule])}")

COMBOS = {
    "M1 SPY above its 10-day": lambda g: g.spy_above10 == 1,
    "M2 SPY at least 3% below its 60-day high": lambda g: g.spy_dd60 > 0.03,
    "M3 VIX at least 25% off its 15-day peak": lambda g: g.vix_off_peak > 0.25,
    "M1 + M2": lambda g: (g.spy_above10 == 1) & (g.spy_dd60 > 0.03),
    "M1 or M3": lambda g: (g.spy_above10 == 1) | (g.vix_off_peak > 0.25),
    "(M1 or M3) + M2": lambda g: ((g.spy_above10 == 1) | (g.vix_off_peak > 0.25)) & (g.spy_dd60 > 0.03),
    "M1 + M2 + days to cover <= 5": lambda g: (g.spy_above10 == 1) & (g.spy_dd60 > 0.03) & ~(g.dtc > 5),
    "M1 + M2 + RSI <= 65": lambda g: (g.spy_above10 == 1) & (g.spy_dd60 > 0.03) & (g.rsi <= 65),
    "M1 + M2 + depth >= 15%": lambda g: (g.spy_above10 == 1) & (g.spy_dd60 > 0.03) & (g.dd60 >= 0.15),
    "M1 + M2 + dtc <= 5 + RSI <= 65 + vol < 3x": lambda g: (g.spy_above10 == 1) & (g.spy_dd60 > 0.03) & ~(g.dtc > 5) & (g.rsi <= 65) & (g.vol_r < 3),
}
print("\n== Combined filters (current exits)")
yrs_old = max((old["sig"].max() - old["sig"].min()).days / 365, 1)
yrs_new = max((new["sig"].max() - new["sig"].min()).days / 365, 1)
for name, f in COMBOS.items():
    a, b = old[f(old)], new[f(new)]
    print(f"  {name:50}{stat(a):<46}{stat(b)}   (~{len(a) / yrs_old:.0f} and {len(b) / yrs_new:.0f} a year)")
    for ex in ("B sell half at +1R, rest to breakeven + trail", "D trail 3 ATR after +1R"):
        if name == "M1 + M2":
            print(f"    with exit {ex:40}{stat(a, ex):<46}{stat(b, ex)}")

print("\n== Exit variants (same entries)")
for name in EXITS:
    print(f"  {name:50}{stat(old, name):<46}{stat(new, name)}")

FILTERS = {
    "relative strength vs SPY, 3 months": ("rs63", [-9, -0.15, 0, 0.15, 9]),
    "held up vs SPY (SPY drawdown - stock drawdown)": ("held_up", [-9, -0.15, -0.05, 0, 9]),
    "pullback depth below 60-day high": ("dd60", [0, 0.10, 0.15, 0.20, 0.35, 9]),
    "close location in day's range": ("close_loc", [-0.01, 0.5, 0.75, 0.9, 1.01]),
    "reversal day move, in ATRs": ("day_atr", [-9, 0.5, 1.0, 1.5, 99]),
    "reversal day volume vs 20-day": ("vol_r", [0, 1.0, 1.5, 2.0, 3.0, 999]),
    "volume dry-up before (10-day vs 50-day)": ("dryup", [0, 0.7, 0.85, 1.0, 1.2, 99]),
    "above the 200-day": ("above200", [-0.5, 0.5, 1.5]),
    "ADX": ("adx", [0, 15, 20, 25, 35, 999]),
    "RSI": ("rsi", [0, 45, 55, 65, 100]),
    "stop distance (% of price)": ("stop_pct", [0, 0.04, 0.07, 0.10, 0.15, 9]),
    "SPY above its 10-day avg": ("spy_above10", [-0.5, 0.5, 1.5]),
    "SPY above its 20-day avg": ("spy_above20", [-0.5, 0.5, 1.5]),
    "SPY up over the last 5 days": ("spy_up5", [-0.5, 0.5, 1.5]),
    "SPY drawdown from 60-day high": ("spy_dd60", [-0.01, 0.03, 0.06, 0.10, 1]),
    "VIX level": ("vix", [0, 15, 20, 25, 35, 999]),
    "VIX off its 15-day peak": ("vix_off_peak", [-0.01, 0.05, 0.15, 0.25, 1]),
    "earnings due within 12 sessions": ("earn_soon", [-0.5, 0.5, 1.5]),
    "missed estimates in the last 20 sessions": ("recent_miss", [-0.5, 0.5, 1.5]),
    "days to cover": ("dtc", [0, 2, 5, 10, 9999]),
}
print("\n== Filters (current exits). Compare each bucket with 'All reversal trades' above.")
for label, (col, bins) in FILTERS.items():
    print(f"\n-- {label}")
    cut_old = pd.cut(old[col], bins)
    cut_new = pd.cut(new[col], bins)
    for b in cut_old.cat.categories:
        print(f"  {str(b):24}{'':28}{stat(old[cut_old == b]):<46}{stat(new[cut_new == b])}")
    print(f"  {'(no data)':52}{stat(old[old[col].isna()]):<46}{stat(new[new[col].isna()])}")

# ------------------------------------------------------------------ model trained on reversal outcomes
FEATS = ["rs63", "held_up", "dd60", "close_loc", "day_atr", "vol_r", "dryup", "above200", "adx", "rsi",
         "stop_pct", "spy_above10", "spy_above20", "spy_up5", "spy_dd60", "vix", "vix_off_peak",
         "earn_soon", "recent_miss", "dtc"]
try:
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    X_old, X_new = old[FEATS].astype(float), new[FEATS].astype(float)
    y_old = old[BASE].clip(-1.5, 6)
    print("\n== Model trained on 2016-2023 reversal results, ranked on the last 3 years (thirds by predicted R)")
    gb = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=80,
                                       random_state=0).fit(X_old, y_old)
    med = X_old.median()
    mu, sd = X_old.fillna(med).mean(), X_old.fillna(med).std().replace(0, 1)
    rd = Ridge(alpha=10.0).fit((X_old.fillna(med) - mu) / sd, y_old)
    for name, pred in (("gradient boosting", gb.predict(X_new)), ("linear", rd.predict((X_new.fillna(med) - mu) / sd))):
        q = pd.qcut(pd.Series(pred, index=new.index).rank(method="first"), 3, labels=["low", "mid", "high"])
        print(f"  {name}")
        for lab in ("low", "mid", "high"):
            print(f"    {lab:6} third  {stat(new[q == lab])}")
    print("  linear weights (per 1 std):", ", ".join(f"{f} {w:+.2f}" for f, w in sorted(zip(FEATS, rd.coef_), key=lambda x: -abs(x[1]))[:10]))
except Exception as exc:
    print("model step skipped:", repr(exc))
log("done")
