"""
SQUEEZE: the low-priced / small-cap momentum moves (BYND +30% in a week, Dec 2026) that the main
scanner can never see, because it only looks at stocks >= $10 with >= $50M/day of trading.

Two alerts, both pushed separately from the main scan and marked as speculative:

  RADAR    (before a move, information only): a stock that has already collapsed (>= 60% under
           its 52-week high) where buying volume is quietly building -- 5-day volume well above
           normal, more volume on up days than down days, price back above the 20-day average --
           but the price has NOT run yet. Ranked by "fuel": small float and high short interest.
  IGNITION (day 1 of a move, a trade plan): a +10% day on 3x normal volume, closing near the high
           and above the 20-day high, not already up 100%. Plan: buy-stop above that day's high,
           stop at that day's low, first target 2R (your 2:1 minimum), then trail.

Honest limits: nothing reliably flags these before they start. Many are news, index additions
(BYND: Russell Microcap add, announced Dec 4) or social-media pumps, and most "radar" names never
move. RADAR is a shortlist to watch; IGNITION is the realistic place to get in. Run the backtest
(python signal_scanner.py --squeeze-backtest) before trusting either: it reports how often RADAR
names actually ran versus the base rate, and the average R of the IGNITION plan.
"""
from datetime import date

import numpy as np
import pandas as pd

# ----------------------------- SETTINGS --------------------------------
SQ_MIN_PRICE = 1.0
SQ_MAX_PRICE = 20.0            # above this, the liquid names are already in the main scan
SQ_MIN_DOLLAR_VOL = 2_000_000  # 20-day average dollar volume
SQ_PERIOD = "2y"               # history downloaded for the squeeze-only names

RADAR_DRAWDOWN = 0.60          # >= 60% below the 52-week high
RADAR_VOL_MULT = 1.5           # 5-day average volume >= 1.5x the prior 50-day average
RADAR_UPDOWN = 1.8             # 10-day volume on up days / volume on down days
RADAR_MAX_RUN = 0.20           # not up more than 20% over 10 sessions (hasn't run yet)
RADAR_MIN_RUN = -0.05          # ...and not falling: a sliding stock with one big day isn't accumulation
RADAR_BUSY_DAYS = 3            # at least 3 of the last 5 days on >= 1.2x normal volume (steady, not one spike)
RADAR_COOLDOWN = 10

IGN_MIN_GAIN = 0.10            # day's close >= +10%
IGN_VOL_MULT = 3.0             # day's volume >= 3x the prior 50-day average
IGN_CLOSE_POS = 0.70           # closed in the top 30% of the day's range
IGN_MAX_RUN10 = 1.0            # skip if already +100% over 10 sessions (late, chasing)
IGN_VALID_DAYS = 3             # cancel the buy-stop after this many sessions
IGN_TRIGGER_BUFFER = 0.002     # buy-stop 0.2% above the ignition day's high
IGN_MAX_RISK_PCT = 0.25        # stop more than 25% under the buy-stop = flagged as too wide
IGN_COOLDOWN = 5

TARGET_R = 2.0                 # first target
TRAIL_ATR = 3.0                # after the target is hit, trail the rest at high - 3 ATR
MAX_HOLD = 20
SLIPPAGE_BPS = 30.0            # low-priced stocks have wide spreads (backtest only)

MAX_RADAR = 8
MAX_IGNITION = 8
FUEL_LOOKUPS = 30              # yfinance .info calls per scan (slow), candidates only
RUN_PCT = 0.30                 # "it ran" = high reaches +30% within RUN_DAYS
RUN_DAYS = 20
# -----------------------------------------------------------------------


def add_sq(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
    df["vol50"] = v.rolling(50).mean().shift(1)            # prior 50 days, so a spike isn't in its own baseline
    df["dvol20"] = (c * v).rolling(20).mean()
    df["hi252"] = h.rolling(252, min_periods=120).max()
    df["drawdown"] = 1 - c / df["hi252"]
    df["ema20"] = c.ewm(span=20, adjust=False).mean()
    df["chg1"] = c / c.shift(1) - 1
    df["run10"] = c / c.shift(10) - 1
    up = v.where(c > c.shift(1), 0.0).rolling(10).sum()
    dn = v.where(c < c.shift(1), 0.0).rolling(10).sum()
    df["updown"] = up / dn.replace(0, np.nan)
    df["vol_x"] = v / df["vol50"]
    df["vol5_x"] = v.rolling(5).mean() / df["vol50"]
    df["busy5"] = (v > 1.2 * df["vol50"]).astype(int).rolling(5).sum()
    rng = (h - l).replace(0, np.nan)
    df["close_pos"] = (c - l) / rng
    df["hi20_prior"] = h.rolling(20).max().shift(1)
    prev = c.shift(1)
    tr = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    # prior close inside the price band, so a stock that ignites from $9 to $11 still counts
    band = c.shift(1).between(SQ_MIN_PRICE, SQ_MAX_PRICE) & (df["dvol20"] >= SQ_MIN_DOLLAR_VOL)
    df["sq_ok"] = band
    df["ignition"] = (
        band & (df["chg1"] >= IGN_MIN_GAIN) & (df["vol_x"] >= IGN_VOL_MULT)
        & (df["close_pos"] >= IGN_CLOSE_POS) & (c > df["hi20_prior"]) & (df["run10"] <= IGN_MAX_RUN10)
    )
    df["radar"] = (
        band & (df["drawdown"] >= RADAR_DRAWDOWN) & (df["vol5_x"] >= RADAR_VOL_MULT)
        & (df["updown"] >= RADAR_UPDOWN) & df["run10"].between(RADAR_MIN_RUN, RADAR_MAX_RUN, inclusive="left")
        & (df["busy5"] >= RADAR_BUSY_DAYS) & (c > df["ema20"])
        & ~df["ignition"]
    )
    df["ign_trigger"] = h * (1 + IGN_TRIGGER_BUFFER)
    df["ign_stop"] = l
    return df


# ----------------------------- LIVE SCAN -------------------------------
def _fuel(sym: str) -> dict:
    """Float / short interest from Yahoo. Often blocked on GitHub's runners ("Invalid Crumb"),
    so FINRA short interest (scan_squeeze's short_fn) is the main source; this only adds float."""
    try:
        import yfinance as yf
        i = yf.Ticker(sym).info or {}
    except Exception:
        return {}
    return dict(float_sh=i.get("floatShares"), short_pct=i.get("shortPercentOfFloat"),
                short_ratio=i.get("shortRatio"), mcap=i.get("marketCap"), name=i.get("shortName"))


def _fuel_text(f: dict) -> str:
    bits = []
    if f.get("mcap"):
        bits.append(f"mkt cap ${f['mcap'] / 1e6:,.0f}M")
    if f.get("float_sh"):
        bits.append(f"float {f['float_sh'] / 1e6:,.1f}M sh")
    if f.get("short_pct") is not None:
        bits.append(f"short {f['short_pct'] * 100:.0f}% of float")
    if f.get("short_ratio") is not None:
        bits.append(f"days to cover {f['short_ratio']:.1f}")
    if f.get("finra_short"):
        bits.append(f"{f['finra_short'] / 1e6:,.1f}M sh short (FINRA {f['finra_date']})")
    return " | ".join(bits)


def _fuel_score(f: dict) -> float:
    """Higher = more squeeze fuel: small float, heavily shorted."""
    s = 0.0
    fl = f.get("float_sh")
    if fl:
        s += 2 if fl < 20e6 else 1 if fl < 50e6 else 0
    sp = f.get("short_pct")
    if sp is not None:
        s += 2 if sp >= 0.20 else 1 if sp >= 0.10 else 0
    dtc = f.get("short_ratio") or 0
    s += 2 if dtc >= 5 else 1 if dtc >= 3 else 0
    return s


def _cooling(state: dict, sym: str, today: date, days: int) -> bool:
    a = state["alerts"].get(f"{sym}:sq")
    return bool(a) and (today - date.fromisoformat(a["date"])).days < days


def scan_squeeze(data: dict, state: dict, today: date, risk_dollars: float, max_position: float,
                 short_fn=None):
    """Returns (blocks for the push, new state entries, json rows, #ignition, #radar).
    short_fn(symbols) -> {sym: (shares short, settlement date)} (FINRA)."""
    radar, ign = [], []
    for sym, raw in data.items():
        if raw is None or len(raw) < 130:
            continue
        try:
            d = add_sq(raw)
        except Exception:
            continue
        last = d.iloc[-1]
        row = dict(symbol=sym, close=float(last["close"]), chg1=float(last["chg1"]), vol_x=float(last["vol_x"]),
                   drawdown=float(last["drawdown"]), run10=float(last["run10"]), atr=float(last["atr"]),
                   vol5_x=float(last["vol5_x"]), vol_avg20=float(d["volume"].tail(20).mean()), updown=float(last["updown"]) if pd.notna(last["updown"]) else None,
                   asof=str(d.index[-1].date()))
        if bool(last["ignition"]) and not _cooling(state, sym, today, IGN_COOLDOWN):
            trig, stop = float(last["ign_trigger"]), float(last["ign_stop"])
            risk = trig - stop
            row.update(trigger=trig, stop=stop, risk_pct=risk / trig, target=trig + TARGET_R * risk,
                       shares=int(min(risk_dollars / risk, max_position / trig)) if risk > 0 else 0)
            ign.append(row)
        elif bool(last["radar"]) and not _cooling(state, sym, today, RADAR_COOLDOWN):
            radar.append(row)

    # biggest volume first, then add fuel to the top candidates only (Yahoo .info is slow)
    ign.sort(key=lambda r: -r["vol_x"])
    radar.sort(key=lambda r: -(r["vol5_x"] * (r["updown"] or 0)))
    n_radar = max(FUEL_LOOKUPS - MAX_IGNITION * 2, MAX_RADAR)
    cand = ign[:MAX_IGNITION * 2] + radar[:n_radar]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex:
        fuel = dict(ex.map(lambda r: (r["symbol"], _fuel(r["symbol"])), cand))
    si = {}
    if short_fn is not None and cand:
        try:
            si = short_fn([r["symbol"] for r in cand])
        except Exception as exc:
            print(f"  squeeze short interest unavailable ({exc})")
    for r in ign + radar:
        f = {k: v for k, v in fuel.get(r["symbol"], {}).items() if v is not None}
        if r["symbol"] in si:
            sh, dt = si[r["symbol"]]
            f["finra_short"], f["finra_date"] = sh, dt
            if f.get("short_ratio") is None and r["vol_avg20"] > 0:
                f["short_ratio"] = sh / r["vol_avg20"]   # days to cover at the 20-day average volume
        r["fuel"] = f
        r["fuel_score"] = _fuel_score(r["fuel"])
    ign = sorted(ign[:MAX_IGNITION * 2], key=lambda r: (-r["fuel_score"], -r["vol_x"]))[:MAX_IGNITION]
    radar = sorted(radar[:n_radar], key=lambda r: (-r["fuel_score"], -r["vol5_x"]))[:MAX_RADAR]

    blocks = []
    for r in ign:
        wide = r["risk_pct"] > IGN_MAX_RISK_PCT
        blocks.append(
            f"IGNITION {r['symbol']}: +{r['chg1'] * 100:.0f}% on {r['vol_x']:.1f}x volume, "
            f"{r['drawdown'] * 100:.0f}% under its 52-week high\n"
            f"  buy-stop {r['trigger']:.2f} (above today's high) | stop {r['stop']:.2f} "
            f"({r['risk_pct'] * 100:.0f}%) | 2R target {r['target']:.2f} | ~{r['shares']} sh"
            f" | cancel after {IGN_VALID_DAYS} sessions"
            + ("\n  stop is very wide: skip, or size down" if wide else "")
            + (f"\n  {_fuel_text(r['fuel'])}" if _fuel_text(r["fuel"]) else "")
        )
    if radar:
        lines = []
        for r in radar:
            ft = _fuel_text(r["fuel"])
            lines.append(f"  {r['symbol']} {r['close']:.2f}: {r['drawdown'] * 100:.0f}% off high, "
                         f"5-day vol {r['vol5_x']:.1f}x, up/down vol {r['updown']:.1f}, "
                         f"{r['run10'] * 100:+.0f}% in 10 days" + (f"\n    {ft}" if ft else ""))
        blocks.append("RADAR (volume building before any move; watch only, no trade yet):\n" + "\n".join(lines))
    if blocks:
        blocks.append("Speculative low-priced stocks: big gaps both ways, wide spreads. "
                      "Use limit orders, small size. Alerts only, not advice.")
    new = {f"{r['symbol']}:sq": {"kind": k, "date": today.isoformat()}
           for k, rows in (("ignition", ign), ("radar", radar)) for r in rows}
    rows = [dict(kind="ignition", **r) for r in ign] + [dict(kind="radar", **r) for r in radar]
    return blocks, new, rows, len(ign), len(radar)


# ------------------------------ BACKTEST -------------------------------
def _simulate_ignition(d: pd.DataFrame) -> list[dict]:
    o, h, l, c, atr = (d[k].values for k in ("open", "high", "low", "close", "atr"))
    sig, trig, stp = d["ignition"].values, d["ign_trigger"].values, d["ign_stop"].values
    slip = SLIPPAGE_BPS / 10000.0
    out, pending, pos = [], None, None
    for i in range(1, len(d)):
        if pos is None and pending is None and sig[i - 1]:
            pending = dict(trigger=trig[i - 1], stop=stp[i - 1], expires=i + IGN_VALID_DAYS - 1)
        if pos is None and pending is not None:
            if i > pending["expires"]:
                pending = None
            elif h[i] >= pending["trigger"]:
                fill = max(o[i], pending["trigger"]) * (1 + slip)
                risk = pending["trigger"] - pending["stop"]
                if 0 < risk and pending["stop"] < fill and risk / pending["trigger"] <= IGN_MAX_RISK_PCT:
                    pos = dict(entry=fill, stop=pending["stop"], risk=risk, i0=i, high=fill,
                               target=pending["trigger"] + TARGET_R * risk, half=False, banked=0.0,
                               ran=False)
                pending = None
                if pos is None:
                    continue
        if pos is None:
            continue
        if h[i] >= pos["entry"] * (1 + RUN_PCT) and i - pos["i0"] < RUN_DAYS:
            pos["ran"] = True
        px = None
        if l[i] <= pos["stop"]:
            px = min(o[i], pos["stop"]) * (1 - slip)
        elif not pos["half"] and h[i] >= pos["target"]:
            # bank half at 2R, move the stop on the rest to breakeven, then trail
            pos["half"], pos["banked"] = True, 0.5 * (max(o[i], pos["target"]) - pos["entry"]) / pos["risk"]
            pos["stop"] = max(pos["stop"], pos["entry"])
        if px is None and i - pos["i0"] >= MAX_HOLD:
            px = c[i] * (1 - slip)
        if px is None:
            pos["high"] = max(pos["high"], h[i])
            if pos["half"]:
                pos["stop"] = max(pos["stop"], pos["high"] - TRAIL_ATR * atr[i])
            continue
        rest = (px - pos["entry"]) / pos["risk"]
        r = pos["banked"] + (0.5 if pos["half"] else 1.0) * rest
        out.append(dict(r=r, date=d.index[pos["i0"]], ran=pos["ran"], risk_pct=pos["risk"] / pos["entry"]))
        pos = None
    return out


def _forward(d: pd.DataFrame, mask: pd.Series, dedupe: int = 10) -> list[dict]:
    """For each signal day (one per `dedupe` sessions), did the high reach +30% within 20 sessions,
    what was the 20-session return, and did it fall 30% first."""
    c, h, l = d["close"].values, d["high"].values, d["low"].values
    idx = np.flatnonzero(mask.fillna(False).values)
    out, last = [], -10**9
    for i in idx:
        if i - last < dedupe or i + RUN_DAYS >= len(d):
            continue
        last = i
        fh, fl = h[i + 1:i + 1 + RUN_DAYS], l[i + 1:i + 1 + RUN_DAYS]
        up_hit = np.flatnonzero(fh >= c[i] * (1 + RUN_PCT))
        dn_hit = np.flatnonzero(fl <= c[i] * (1 - RUN_PCT))
        out.append(dict(ran=len(up_hit) > 0, crashed_first=len(dn_hit) > 0 and (not len(up_hit) or dn_hit[0] < up_hit[0]),
                        ret20=c[i + RUN_DAYS] / c[i] - 1, date=d.index[i]))
    return out


def _fmt_forward(name: str, rows: list[dict]) -> str:
    if not rows:
        return f"  {name:<34}: no signals"
    ran = np.mean([r["ran"] for r in rows])
    crash = np.mean([r["crashed_first"] for r in rows])
    med = np.median([r["ret20"] for r in rows])
    return (f"  {name:<34}: {len(rows):>6} | ran +{RUN_PCT:.0%} {ran:6.1%} | fell -{RUN_PCT:.0%} first {crash:6.1%}"
            f" | median 20-day {med:+6.1%}")


def backtest_squeeze(data: dict, summarize):
    radar, base_all, base_dd, ign_fwd, trades = [], [], [], [], []
    tested = 0
    for sym, raw in data.items():
        if raw is None or len(raw) < 200:
            continue
        d = add_sq(raw)
        tested += 1
        radar += _forward(d, d["radar"])
        base_all += _forward(d, d["sq_ok"], dedupe=20)
        base_dd += _forward(d, d["sq_ok"] & (d["drawdown"] >= RADAR_DRAWDOWN), dedupe=20)
        ign_fwd += _forward(d, d["ignition"])
        trades += _simulate_ignition(d)

    print(f"\nSQUEEZE backtest: {tested} stocks priced ${SQ_MIN_PRICE:.0f}-{SQ_MAX_PRICE:.0f}, "
          f">= ${SQ_MIN_DOLLAR_VOL / 1e6:.0f}M/day\n")
    print(f"How often a stock ran +{RUN_PCT:.0%} within {RUN_DAYS} sessions of the signal (close to high):")
    print(_fmt_forward("any day (base rate)", base_all))
    print(_fmt_forward(f">= {RADAR_DRAWDOWN:.0%} off high (base rate)", base_dd))
    print(_fmt_forward("RADAR signal", radar))
    print(_fmt_forward("IGNITION day (from its close)", ign_fwd))
    if base_dd and radar:
        lift = np.mean([r["ran"] for r in radar]) / max(np.mean([r["ran"] for r in base_dd]), 1e-9)
        print(f"  RADAR lift over the beaten-down base rate: {lift:.2f}x "
              f"({'useful' if lift >= 1.5 else 'weak' if lift >= 1.15 else 'no real edge'})")
    rs = [t["r"] for t in trades]
    print(f"\nIGNITION trade plan (buy-stop over the day's high, stop at its low, half off at {TARGET_R:.0f}R, "
          f"trail the rest {TRAIL_ATR:.0f} ATR, {SLIPPAGE_BPS:.0f}bps slippage each way):")
    print(f"  all      : {summarize(rs)}")
    if trades:
        last = max(t["date"] for t in trades)
        print(f"  last 12m : {summarize([t['r'] for t in trades if t['date'] >= last - pd.Timedelta(days=365)])}")
        for y in sorted({t["date"].year for t in trades}):
            print(f"  {y}     : {summarize([t['r'] for t in trades if t['date'].year == y])}")
    print("\nCaveat: the stock list is today's (delisted names are missing), which flatters the results.")
