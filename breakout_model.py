"""
Breakout odds model for the signal scanner.

For every stock in an uptrend that is sitting close under its 60-day high (a "candidate"), it
estimates from history:

  p_fill : probability the buy-stop just above the 60-day high is hit within BO_WINDOW sessions
  p_win  : probability that, once filled, price reaches +BO_TARGET_R x risk before the stop
  ev     : expected result in R for the whole plan (no fill counts as 0R)

Two logistic regressions on features known at the close, trained on the whole US market.
Train / refresh with:   python signal_scanner.py --train --universe all
That prints an out-of-sample check (the last 3 years are held out) and writes breakout_model.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_FILE = Path(__file__).resolve().parent / "breakout_model.json"

BO_WINDOW = 10         # sessions the buy-stop stays live
BO_TARGET_R = 2.0      # "win" = reaches entry + 2R before the stop
BO_MAX_DAYS = 40       # after this many sessions an open trade is closed at the close
CAND_MAX_DIST = 0.08   # candidates are within 8% under the 60-day high
HOLDOUT_YEARS = 3

FEATURES = [
    "f_dist",        # % below the 60-day high
    "f_range",       # 10-day range in ATRs (base tightness)
    "f_atr_contr",   # ATR / its 20-day average
    "f_vol_dry",     # 5-day / 20-day volume
    "f_rsi", "f_adx",
    "f_atr_pct",     # ATR as % of price (volatility)
    "f_ret126",      # 6-month return
    "f_rel63",       # 3-month return minus SPY's
    "f_close_pos",   # where the close sits in the day's range
    "f_days_hi",     # sessions since the 60-day high was set
    "f_updown",      # log of up-day / down-day volume, 50 days
    "f_ema20_slope",
    "f_vol_today",   # today's volume / 20-day average
    "f_risk_pct",    # stop distance as % of the trigger
    "f_mkt",         # SPY above its 50 EMA and 50 > 200
    "f_coil",        # the existing COIL rule is true
]


# ------------------------------ features ---------------------------------
def add_features(df: pd.DataFrame, spy: pd.DataFrame | None) -> pd.DataFrame:
    """df comes from signal_scanner.add_indicators(); spy too (or None)."""
    d = df
    low10 = d["low"].rolling(10).min()
    d["f_dist"] = d["dist_to_res"]
    d["f_range"] = (d["high"].rolling(10).max() - low10) / d["atr"]
    d["f_atr_contr"] = d["atr"] / d["atr_avg20"]
    d["f_vol_dry"] = d["vol_avg5"] / d["vol_avg20"]
    d["f_rsi"] = d["rsi"]
    d["f_adx"] = d["adx"]
    d["f_atr_pct"] = d["atr"] / d["close"]
    d["f_ret126"] = d["close"] / d["close"].shift(126) - 1
    if spy is not None and len(spy):
        s = spy.reindex(d.index).ffill()
        d["f_rel63"] = d["close"] / d["close"].shift(63) - s["close"] / s["close"].shift(63)
        d["f_mkt"] = ((s["close"] > s["ema50"]) & (s["ema50"] > s["ema200"])).astype(float)
    else:
        d["f_rel63"] = d["close"] / d["close"].shift(63) - 1
        d["f_mkt"] = 1.0
    rng = (d["high"] - d["low"]).replace(0, np.nan)
    d["f_close_pos"] = ((d["close"] - d["low"]) / rng).fillna(0.5)
    h = d["high"].to_numpy()
    days = np.full(len(d), np.nan)
    if len(h) >= 60:
        win = np.lib.stride_tricks.sliding_window_view(h, 60)
        days[59:] = win[:, ::-1].argmax(axis=1)  # 0 = the high was set today
    d["f_days_hi"] = days
    up = (d["close"] > d["close"].shift(1)).astype(float)
    upv = (d["volume"] * up).rolling(50).sum()
    dnv = (d["volume"] * (1 - up)).rolling(50).sum()
    d["f_updown"] = np.log((upv + 1) / (dnv + 1))
    d["f_ema20_slope"] = d["ema20"] / d["ema20"].shift(5) - 1
    d["f_vol_today"] = d["vol_ratio"]
    d["f_risk_pct"] = (d["coil_trigger"] - d["coil_stop"]) / d["coil_trigger"]
    d["f_coil"] = d["is_coil"].astype(float)
    warm = pd.Series(np.arange(len(d)) >= 200, index=d.index)
    d["cand"] = (
        warm & d["liquid"]
        & (d["close"] < d["resistance"]) & (d["dist_to_res"] <= CAND_MAX_DIST)
        & (d["close"] > d["ema50"]) & (d["ema50"] > d["ema200"])
        & (d["coil_trigger"] > d["coil_stop"])
        & d[FEATURES].notna().all(axis=1)
    )
    return d


# ------------------------------ labels -----------------------------------
def add_labels(d: pd.DataFrame) -> pd.DataFrame:
    """fill (0/1), win (0/1, only when filled) and r (plan result in R; 0 if never filled).
    NaN when the outcome is not known yet (too close to the end of the data)."""
    o, h, l, c = (d[k].to_numpy() for k in ("open", "high", "low", "close"))
    trig, stp = d["coil_trigger"].to_numpy(), d["coil_stop"].to_numpy()
    n = len(d)
    fill, win, r = (np.full(n, np.nan) for _ in range(3))
    for t in np.flatnonzero(d["cand"].to_numpy()):
        risk = trig[t] - stp[t]
        w = h[t + 1:t + 1 + BO_WINDOW]
        hit = np.flatnonzero(w >= trig[t])
        if hit.size == 0:
            if t + BO_WINDOW < n:
                fill[t], r[t] = 0.0, 0.0
            continue
        f = t + 1 + hit[0]
        entry = max(o[f], trig[t])
        target = trig[t] + BO_TARGET_R * risk
        end = f + BO_MAX_DAYS
        seg_l, seg_h = l[f:min(end, n - 1) + 1], h[f:min(end, n - 1) + 1]
        s_hit = np.flatnonzero(seg_l <= stp[t])
        t_hit = np.flatnonzero(seg_h >= target)
        si = s_hit[0] if s_hit.size else np.inf
        ti = t_hit[0] if t_hit.size else np.inf
        fill[t] = 1.0
        if si == np.inf and ti == np.inf:
            if end > n - 1:
                fill[t] = np.nan  # still running
                continue
            win[t], r[t] = 0.0, (c[end] - entry) / risk
        elif si <= ti:  # stop first (also when both on the same bar)
            px = min(o[f + int(si)], stp[t]) if si > 0 else stp[t]
            win[t], r[t] = 0.0, (px - entry) / risk
        else:
            px = max(o[f + int(ti)], target) if ti > 0 else target
            win[t], r[t] = 1.0, (px - entry) / risk
    d["y_fill"], d["y_win"], d["y_r"] = fill, win, r
    return d


# ------------------------------ model ------------------------------------
def _fit_logit(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 30):
    """L2-regularised logistic regression by Newton's method. X is already standardised."""
    n, k = X.shape
    Xb = np.hstack([np.ones((n, 1)), X])
    w = np.zeros(k + 1)
    reg = np.full(k + 1, l2)
    reg[0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Xb @ w, -30, 30)))
        g = Xb.T @ (p - y) + reg * w
        hdiag = p * (1 - p)
        H = (Xb * hdiag[:, None]).T @ Xb + np.diag(reg)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-6:
            break
    return w


def _logit_p(w, Xs):
    return 1 / (1 + np.exp(-np.clip(w[0] + Xs @ w[1:], -30, 30)))


def fit(rows: pd.DataFrame) -> dict:
    X = rows[FEATURES].to_numpy(float)
    lo, hi = np.percentile(X, 1, axis=0), np.percentile(X, 99, axis=0)
    Xc = np.clip(X, lo, hi)
    mu, sd = Xc.mean(axis=0), Xc.std(axis=0)
    sd[sd == 0] = 1.0
    Xs = (Xc - mu) / sd
    w_fill = _fit_logit(Xs, rows["y_fill"].to_numpy(float))
    filled = rows["y_fill"].to_numpy() == 1
    wins = rows["y_win"].to_numpy()
    ok = filled & ~np.isnan(wins)
    w_win = _fit_logit(Xs[ok], wins[ok])
    return dict(features=FEATURES, lo=lo.tolist(), hi=hi.tolist(), mu=mu.tolist(), sd=sd.tolist(),
                w_fill=w_fill.tolist(), w_win=w_win.tolist())


def predict(model: dict, rows: pd.DataFrame) -> pd.DataFrame:
    X = rows[model["features"]].to_numpy(float)
    X = np.clip(X, np.array(model["lo"]), np.array(model["hi"]))
    Xs = (X - np.array(model["mu"])) / np.array(model["sd"])
    p_fill = _logit_p(np.array(model["w_fill"]), Xs)
    p_win = _logit_p(np.array(model["w_win"]), Xs)
    # map raw scores onto what really happened in the held-out years (fixes over-confidence)
    for name in ("fill", "win"):
        cal = model.get(f"cal_{name}")
        if cal:
            p = p_fill if name == "fill" else p_win
            p[:] = np.interp(p, cal["pred"], cal["real"])
    # win pays about +BO_TARGET_R, a stopped-out trade about -1R
    ev = p_fill * (p_win * BO_TARGET_R - (1 - p_win) * 1.0)
    return pd.DataFrame(dict(p_fill=p_fill, p_win=p_win, ev=ev), index=rows.index)


def load_model() -> dict | None:
    try:
        return json.loads(MODEL_FILE.read_text())
    except Exception:
        return None


# ------------------------------ training ---------------------------------
def _auc(y, p):
    y = np.asarray(y)
    pos, neg = y == 1, y == 0
    if not pos.any() or not neg.any():
        return float("nan")
    ranks = pd.Series(p).rank().to_numpy()
    return (ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum())


def build_dataset(data: dict, spy: pd.DataFrame | None, add_indicators, min_bars: int) -> pd.DataFrame:
    rows = []
    for sym, raw in data.items():
        if len(raw) < min_bars:
            continue
        d = add_labels(add_features(add_indicators(raw), spy))
        sel = d[d["cand"] & d["y_fill"].notna()]
        if len(sel):
            sel = sel[FEATURES + ["y_fill", "y_win", "y_r", "is_coil"]].copy()
            sel["sym"] = sym
            rows.append(sel)
    return pd.concat(rows) if rows else pd.DataFrame()


def report(test: pd.DataFrame, pred: pd.DataFrame) -> list[str]:
    """test and pred must share a unique (positional) index."""
    out = []
    t = pd.concat([test, pred], axis=1)
    filled = t[t["y_fill"] == 1]
    out.append(f"Held-out candidates: {len(t):,} (filled {t['y_fill'].mean():.0%}, "
               f"+{BO_TARGET_R:.0f}R wins among filled {filled['y_win'].mean():.0%}, avg plan {t['y_r'].mean():+.3f}R)")
    out.append(f"AUC (0.5 = coin flip, higher is better): breakout {_auc(t['y_fill'], t['p_fill']):.3f} | "
               f"+{BO_TARGET_R:.0f}R win {_auc(filled['y_win'], filled['p_win']):.3f}")
    out.append("")
    out.append("By predicted expected value (deciles, best last):")
    out.append(f"  {'decile':<7}{'pred fill':>10}{'real fill':>10}{'pred win':>10}{'real win':>10}"
               f"{'avg R':>8}{'n':>9}")
    t["dec"] = pd.qcut(t["ev"].rank(method="first"), 10, labels=False) + 1
    for dcl, g in t.groupby("dec"):
        gf = g[g["y_fill"] == 1]
        out.append(f"  {int(dcl):<7}{g['p_fill'].mean():>10.0%}{g['y_fill'].mean():>10.0%}"
                   f"{gf['p_win'].mean():>10.0%}{gf['y_win'].mean():>10.0%}{g['y_r'].mean():>+8.2f}{len(g):>9,}")
    coil = t[t["is_coil"]]
    if len(coil):
        out.append(f"  current COIL rule: fill {coil['y_fill'].mean():.0%}, "
                   f"win {coil.loc[coil['y_fill'] == 1, 'y_win'].mean():.0%}, avg {coil['y_r'].mean():+.2f}R, "
                   f"n {len(coil):,}")
    return out


def calibration(test: pd.DataFrame, pred: pd.DataFrame) -> list[str]:
    """Does '70%' really mean 70%? Bins of predicted probability vs what happened."""
    t = pd.concat([test, pred], axis=1)
    out = ["", "Calibration on held-out data (predicted vs actual):"]
    for col, y, sub in (("p_fill", "y_fill", t), ("p_win", "y_win", t[t["y_fill"] == 1])):
        bins = pd.cut(sub[col], [0, .2, .3, .4, .5, .6, .7, .8, 1.0])
        g = sub.groupby(bins, observed=True).agg(pred=(col, "mean"), real=(y, "mean"), n=(y, "size"))
        label = "breakout" if col == "p_fill" else f"+{BO_TARGET_R:.0f}R win"
        out.append(f"  {label:<10}" + " ".join(f"{r.pred:.0%}->{r.real:.0%}({r.n:,})" for r in g.itertuples()))
    return out


def _calib_map(p: np.ndarray, y: np.ndarray, bins: int = 15) -> dict:
    """Monotone map from predicted to observed rate, from quantile bins of held-out data."""
    q = pd.qcut(pd.Series(p).rank(method="first"), bins, labels=False)
    g = pd.DataFrame(dict(p=p, y=y, q=q)).groupby("q").mean()
    real = np.maximum.accumulate(g["y"].to_numpy())  # keep it monotone
    return dict(pred=g["p"].round(4).tolist(), real=real.round(4).tolist())


def coil_breakdown(test: pd.DataFrame, pred: pd.DataFrame) -> list[str]:
    """Can the odds pick the better trades among the existing COIL signals?"""
    t = pd.concat([test, pred], axis=1)
    c = t[t["is_coil"]].copy()
    out = ["", f"COIL rule signals in the held-out years ({len(c):,}), split into thirds by each odds:"]
    if len(c) < 300:
        return out + ["  too few to split"]
    for col, lab in (("p_fill", "breakout odds"), ("p_win", "+2R odds"), ("ev", "expected value")):
        c["grp"] = pd.qcut(c[col].rank(method="first"), 3, labels=["low", "mid", "high"])
        parts = []
        for name, g in c.groupby("grp", observed=True):
            gf = g[g["y_fill"] == 1]
            parts.append(f"{name}: fill {g['y_fill'].mean():.0%} win {gf['y_win'].mean():.0%} "
                         f"avg {g['y_r'].mean():+.2f}R")
        out.append(f"  by {lab:<15}" + " | ".join(parts))
    return out


def train(data: dict, spy: pd.DataFrame | None, add_indicators, min_bars: int) -> dict:
    ds = build_dataset(data, spy, add_indicators, min_bars)
    if ds.empty:
        raise SystemExit("No training rows.")
    split = ds.index.max() - pd.Timedelta(days=365 * HOLDOUT_YEARS)
    tr, te = ds[ds.index < split], ds[ds.index >= split]
    print(f"{ds['sym'].nunique()} stocks, {len(ds):,} candidate days "
          f"({ds.index.min().date()} .. {ds.index.max().date()}); training < {split.date()}, testing after\n")

    m = fit(tr)
    te = te.reset_index(drop=True)
    lines = report(te, predict(m, te))
    p_te = predict(m, te)
    lines += calibration(te, p_te)
    lines += coil_breakdown(te, p_te)
    filled = (te["y_fill"] == 1).to_numpy()
    cal_fill = _calib_map(p_te["p_fill"].to_numpy(), te["y_fill"].to_numpy(float))
    cal_win = _calib_map(p_te["p_win"].to_numpy()[filled], te["y_win"].to_numpy(float)[filled])
    print("\n".join(lines))

    # final model on everything; alert cut-off = top 10% of candidates by EV
    final = fit(ds)
    final["cal_fill"], final["cal_win"] = cal_fill, cal_win
    final["trained"] = str(ds.index.max().date())
    final["window"], final["target_r"], final["max_days"] = BO_WINDOW, BO_TARGET_R, BO_MAX_DAYS
    final["holdout_report"] = lines
    coefs = sorted(zip(FEATURES, final["w_fill"][1:], final["w_win"][1:]), key=lambda x: -abs(x[1]))
    print("\nWhat drives the odds (standardised weights; + raises the odds):")
    for name, wf, ww in coefs:
        print(f"  {name:<15} breakout {wf:+.2f}   win {ww:+.2f}")
    MODEL_FILE.write_text(json.dumps(final, indent=1))
    print(f"\nSaved {MODEL_FILE.name}. Odds shown in alerts are mapped onto the held-out results.")
    return final
