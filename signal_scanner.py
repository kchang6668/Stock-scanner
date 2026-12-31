"""
Signal scanner v4 (US stocks, USD): finds stocks setting up to break out, and tells
you when to sell. It does NOT place trades. Alerts go to your iPhone via ntfy.

  DIP    : a strong stock in an uptrend just dropped hard. Limit buy, then limit sell a few days later.
  TREND  : confirmed uptrend, a pullback with real room to the 60-day high (R:R >= MIN_RR)
           or a fresh volume-backed breakout.
  REVERSAL WATCH (weak markets): a pulled-back stock just under its 10-day high after a higher low.
           One-day buy-stop above that high, plus an alert during market hours when it crosses
           (--watch-reversals, run by .github/workflows/reversal-watch.yml).
  COIL   : tight base just under the 60-day high. You place a buy-stop above the high,
           so you are in as it breaks out.
           EARLY BUY = the same setup with breakout odds >= EARLY_MIN_ODDS, bought at the
           next open while it is still under the high.
  SELL   : for stocks listed in holdings.json: stop hit, trend broken, time exit, and
           "RAISE STOP" alerts as the trailing stop moves up.

Setup:
    pip install yfinance pandas numpy vaderSentiment lxml html5lib
    Install the free "ntfy" iPhone app, subscribe to your secret topic, then:
    export NTFY_TOPIC="your-secret-topic-name"

holdings.json (edit it in the GitHub app after you buy or sell):
    {"AMD": {"entry": 160.50, "stop": 155.00, "date": "2026-12-15"}}
    Add "kind": "coil" for a breakout-watch or early buy, "kind": "dip" for a dip buy. Delete the entry when you sell.

Usage (run after the close; orders are for the next session):
    python signal_scanner.py                   # scan WATCHLIST, push alerts
    python signal_scanner.py --backtest        # backtest the rules on WATCHLIST
    python signal_scanner.py --universe sp500  # scan / backtest the S&P 500
"""
import argparse
import json
import os
import time
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import breakout_model as bm

HERE = Path(__file__).resolve().parent
TRACK_FILE = HERE / "track.json"           # every alert and how it actually played out (live results)
LATEST_FILE = HERE / "latest_scan.json"   # full results of the last scan, read by app/index.html
STATE_FILE = HERE / "state.json"          # alert history (so you aren't pinged daily for the same setup)
HOLDINGS_FILE = HERE / "holdings.json"    # your open positions

# ----------------------------- CONFIG ---------------------------------
WATCHLIST = ["AAPL", "MSFT", "NVDA", "AVGO", "MRNA", "CBRS", "SNDK", "MU", "AMD", "INTC", "TSLA", "NFLX", "HOOD", "SEZL"]
BUY_THRESHOLD = 3
SELL_THRESHOLD = -2
NEWS_HOURS = 48
WARMUP = 200                   # bars ignored while EMAs/ADX stabilize
MIN_BARS = 260                 # full rules (TREND + COIL) need this much history
YOUNG_MIN_BARS = 60            # newer listings (60..259 bars) get COIL-only checks and holdings alerts

DEFAULT_UNIVERSE = "watchlist" # "watchlist", "sp500", "nasdaq100", or "all" (every liquid US-listed stock)
MIN_PRICE = 10.0               # prior close >= $10
MIN_DOLLAR_VOL_20D = 50_000_000  # 20-day average dollar volume >= $50M (USD)

MARKET_SYMBOL = "QQQ"
REQUIRE_MARKET_UPTREND = False # True = suppress ALL buys when MARKET_SYMBOL < 200 EMA
ADX_PERIOD = 14
MIN_ADX = 20.0                 # TREND needs ADX >= this

# TREND risk/reward
MIN_RR = 1.5                   # minimum reward:risk (1.5 beat 2.0 and 3.0 in a 10-year S&P 500 test)
ATR_PERIOD = 14
ATR_STOP_MULT = 1.5
RESISTANCE_DAYS = 60
BREAKOUT_ATR_MULT = 3.5        # measured move used ONLY when price already closed at a new 60-day high
BREAKOUT_MIN_VOL = 1.2         # a fresh breakout needs volume >= 1.2x its 20-day average
MAX_CHASE_ATR = 0.5            # skip TREND buy if next open > close + 0.5 ATR

# COIL (pre-breakout) parameters
PROXIMITY_PCT = 0.04           # within 4% of 60-day high
ATR_CONTRACTION = 0.95         # ATR <= 95% of its 20-day average
VOL_DRYUP = 0.95               # 5-day avg volume <= 95% of 20-day avg
COIL_RANGE_DAYS = 10
COIL_RANGE_ATR = 3.5           # 10-day high-low range <= 3.5 ATR (tight base)
COIL_MIN_ADX = 10.0
COIL_RSI_MIN, COIL_RSI_MAX = 45, 70
COIL_TRIGGER_BUFFER = 0.001    # buy-stop 0.1% above resistance
COIL_STOP_ATR_BUFFER = 0.5     # stop = coil low - 0.5 ATR
COIL_VALID_DAYS = 10           # cancel the buy-stop if unfilled after this many sessions
COIL_MARKET_SYMBOL = "SPY"     # COIL buys only when this is above its 50 EMA and the 50 EMA is above the 200 EMA
# EARLY BUY: get in BEFORE the breakout, at the next open, while the coil is still under its high.
# research/early_entry_research.py, whole market, same signals, last 3 years (odds model unseen):
#   breakout odds >= 50%: early about +0.12R, win 38%  |  waiting for the buy-stop about +0.13R, win 46%
#   breakout odds <  50%: early +0.00R                 |  buy-stop +0.10R  -> these stay buy-stop only
# 2016-2023, all odds: early +0.15R, buy-stop +0.09R. The differences are within noise. An early buy that
# did not break out within 10 sessions averaged about -0.6R, one that did about +0.6R.
# BUY THE DIP: buy low, sell high in a few days. A strong, lively stock in an uptrend has just dropped hard.
# Limit buy 0.5 ATR under the close (next session only), limit sell 1 ATR above the fill, stop 3 ATR under it,
# out at the next open after 10 sessions. research/dip_live_check.py, whole market, 5 bps slippage:
#   2016-2023: win 74%, avg +0.09R  |  last 3 years: win 72%, avg +0.08R; about 40% of the limits fill
#   Same orders on random days in the same kind of stock: win 68% / 70%, +0.01R / +0.05R.
# Wins average +0.35R and losses -0.6R, so it needs the high win rate. 2022 lost money (57%, -0.10R).
DIP_RSI2 = 10.0                # 2-day RSI under this (set to 0 to turn dip buys off)
DIP_MIN_ATR_PCT = 0.03         # ATR at least 3% of the price
DIP_MIN_RS = 0.70              # 6-month return in the top 30% of the market
DIP_LIMIT_ATR, DIP_SELL_ATR, DIP_STOP_ATR = 0.5, 1.0, 3.0
DIP_MAX_DAYS = 10
MAX_DIP_ALERTS = 10
EARLY_MIN_ODDS = 0.50          # set to 2 to turn early buys off
EARLY_MIN_STOP = 0.015         # no early buy if the stop is under 1.5% away (often pinned at a takeover price)
PUSH_FRESH_BREAKOUTS = False   # False = TREND buys that already closed at a new 60-day high are listed, not pushed
COIL_REQUIRE_MARKET = True     # (these three settings improved COIL in a 10-year S&P 500 test)

# Exit management (identical in the backtest and in live SELL / RAISE STOP alerts)
TRAIL_ATR_MULT = 4.0           # trailing stop = highest high - 4 ATR (beat 3 ATR for TREND and COIL)
TRAIL_AFTER_R = 1.0            # trailing arms once price is +1R
MAX_HOLD_DAYS = 40             # time exit

# Sizing (USD)
RISK_PER_TRADE = 50.0          # dollars lost if the stop is hit
MAX_POSITION = 2500.0
SLIPPAGE_BPS = 5.0             # backtest only

# Alerts
ALERT_COOLDOWN_DAYS = 10       # don't repeat a BUY / BREAKOUT alert for the same ticker within this many days
STOP_RAISE_ATR = 0.25          # only send RAISE STOP when the stop moves up by at least this many ATR
NTFY_MAX_BYTES = 3500          # ntfy's limit is ~4 KB per message; longer alerts are split
SEND_EMPTY = True
MAX_BUY_ALERTS = 10            # per scan; the rest are listed by ticker only (matters for --universe all)
# Which TREND buys are pushed (research/filters_research.py + edge_research.py; odds model refit on
# 2014-2023 and tested on unseen 2023-2026, whole market, real exits). A TREND buy is pushed when
#   (breakout odds >= TREND_MIN_ODDS  OR  an earnings gap-up in the last EGAP_SESSIONS sessions)
#   AND its 6-month return is in the top (1 - TREND_MIN_RS) of the market (--universe all only).
# Last 3 years:  all TREND +0.12R/trade, win 30%  |  odds >= 30% +0.27R, 32%  |  this rule +0.40R, 36%
# (~210 trades a year across the market). 10 years: recent earnings gap-up +0.17R vs +0.07R; RS top 30%
# +0.09R vs +0.05R below it. Breadth, sector strength and the 52-week high did not help consistently.
TREND_MIN_ODDS = 0.30          # set to 0 (and TREND_MIN_RS to 0) to push every TREND buy again
TREND_MIN_RS = 0.70            # 6-month return percentile across the scanned market
EGAP_SESSIONS = 20             # earnings gap-up counts for this many sessions
EGAP_MIN = 0.04                # gap >= 4% on the earnings reaction day ...
EGAP_VOL = 2.0                 # ... on >= 2x the 20-day average volume, closing at or above the open
NASDAQ_EARNINGS = "https://api.nasdaq.com/api/calendar/earnings?date="
MAX_COIL_ALERTS = 10
# REVERSAL: a beaten-down stock turning up, sent only while SPY is NOT in an uptrend (when the
# breakout alerts are paused). From research/reversal_research.py, whole market, real exits:
#   higher low + new 10-day high, 10%+ under the 60-day high: +0.27R (10 yrs) / +0.39R (last 3)
#   pullback 10-35% that reclaims the 20-day on 1.2x volume:   +0.32R / +0.52R
#   random entries with the same exits in those markets:         +0.20R / +0.15R
# In an SPY uptrend both did worse than random, so they are not sent then.
MAX_REV_ALERTS = 10
# REVERSAL WATCH: the "higher low + new 10-day high" rule has a trigger known the night before (the 10-day
# high), so it can be bought during market hours with a one-day buy-stop instead of after the close.
# research/early_reversal_research.py, whole market, weak SPY only, same exits (2016-2023 | last 3 years):
#   bought at the next open after the close confirms it:   win 53%, +0.15R | win 53%, +0.29R
#   buy-stop, trigger within 0.5 ATR of the close:         win 55%, +0.19R | win 53%, +0.28R
#   buy-stop, 0.5-1 ATR away:                              win 55%, +0.22R | win 51%, +0.27R
# About 6 in 10 triggers within 0.5 ATR are touched the next day; about half of those close as a full signal
# (all are counted above). The 20-day reclaim rule won less often when bought early (36%), so it stays a closing signal.
REV_WATCH_ATR = 0.5            # evening list: trigger within this many ATR of the close
REV_LIVE_ATR = 1.0             # checked during market hours: trigger within this many ATR
MAX_REV_WATCH = 10
MAX_REV_HITS = 15              # market-hours alerts per day
# Market gate for every "higher low + new 10-day high" reversal: SPY's average daily range (ATR / price).
# research/reversal_winrate_research.py + reversal_close_gate.py (before the last 3 years | last 3 years):
#   buy-stop, range < 1.75%:  win 35%, -0.09R | win 30%, -0.15R     >= 1.75%: win 60%, +0.28R | win 73%, +0.67R
#   next open, range < 1.75%: win 35%, -0.14R | win 29%, -0.13R     >= 1.75%: win 59%, +0.24R | win 75%, +0.75R
# The big winners are mostly three rebounds (Dec 2018, spring 2020, Apr 2025). The 20-day reclaim rule stayed
# positive below the gate (+0.16R | +0.37R), so it is not gated. Below the gate: shown in the app, not pushed.
REV_MIN_SPY_RANGE = 0.0175     # set to 0 to push reversals in every weak market again
REV_LIVE_HOURS = ((9, 45), (15, 50))   # New York time; leaves a few minutes to place the order before the close

# Earnings / short interest (research/extra_data_research.py, whole market, real exits, 2016-2026):
#  - TREND buys with a report due within 12 sessions averaged +0.02R (vs +0.08R), and after a miss in
#    the last 20 sessions -0.05R, so those are skipped.
#  - Breakouts in lightly shorted stocks (days to cover < 2) averaged +0.24R (+0.44R in the last 3
#    years) vs +0.10R overall, so they are listed first.
EARNINGS_SKIP_SESSIONS = 12    # skip TREND buys with an earnings report in the next N sessions
EARNINGS_MISS_SESSIONS = 20    # skip TREND buys within N sessions after an EPS miss
LOW_DTC = 2.0                  # "lightly shorted": short interest < 2 days of average volume
FINRA_SI = "https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest"
# -----------------------------------------------------------------------


# ------------------------- UNIVERSE LOADER ----------------------------
def get_universe(mode: str) -> list[str]:
    """Fetch broad index constituents to reduce watchlist selection bias."""
    mode = mode.lower()
    if mode == "watchlist":
        return WATCHLIST

    def read_wiki_tables(url: str) -> list[pd.DataFrame]:
        import io
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
        return pd.read_html(io.StringIO(html))

    if mode == "all":
        return all_us_stocks()

    try:
        if mode == "sp500":
            tables = read_wiki_tables("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")
            return tables[0]["Symbol"].str.replace(".", "-", regex=False).tolist()
        if mode == "nasdaq100":
            tables = read_wiki_tables("https://en.wikipedia.org/wiki/Nasdaq-100")
            for t in tables:
                for col in ("Ticker", "Symbol"):
                    if col in t.columns and len(t) >= 95:
                        return t[col].str.replace(".", "-", regex=False).tolist()
    except Exception as exc:
        print(f"Universe fetch failed ({mode}: {exc}), falling back to WATCHLIST.")
    return WATCHLIST


NASDAQ_TRADER = "https://www.nasdaqtrader.com/dynamic/SymDir/"
_EXCLUDE_NAMES = r"Warrant|\bUnits?\b|\bRights?\b|Preferred|Depositary Shares? Representing|\bNotes? due|Debenture|Trust Pref"


def all_us_stocks() -> list[str]:
    """Every common stock on NASDAQ / NYSE / NYSE American (no ETFs, warrants, units, preferreds),
    pre-filtered to the price and dollar-volume rules so only tradable names are downloaded in full."""
    import io
    frames = []
    for name, sym_col in (("nasdaqlisted.txt", "Symbol"), ("otherlisted.txt", "ACT Symbol")):
        try:
            req = urllib.request.Request(NASDAQ_TRADER + name, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                txt = resp.read().decode("utf-8", errors="ignore")
            df = pd.read_csv(io.StringIO(txt), sep="|", dtype=str)
            df = df[~df[sym_col].fillna("").str.startswith("File Creation Time")]
            ok = (df["Test Issue"] == "N") & (df["ETF"] == "N")
            if "Financial Status" in df:
                ok &= df["Financial Status"].fillna("N").isin(["N"])
            ok &= ~df["Security Name"].fillna("").str.contains(_EXCLUDE_NAMES, case=False, regex=True)
            syms = df.loc[ok, sym_col].dropna()
            syms = syms[~syms.str.contains(r"[$=^ ]", regex=True)]
            frames.append(syms.str.replace(".", "-", regex=False))
        except Exception as exc:
            print(f"  symbol list {name} failed: {exc}")
    if not frames:
        print("All-market symbol lists unavailable, falling back to WATCHLIST.")
        return WATCHLIST
    symbols = sorted(set(pd.concat(frames)))
    print(f"All-market: {len(symbols)} listed common stocks, checking price / liquidity ...")

    # cheap first pass: one month of data, keep names that pass (half) the liquidity rule
    keep = []
    for i in range(0, len(symbols), 200):
        batch = symbols[i:i + 200]
        try:
            import yfinance as yf
            raw = yf.download(batch, period="1mo", interval="1d", auto_adjust=True,
                              group_by="ticker", threads=True, progress=False)
        except Exception as exc:
            print(f"  liquidity batch failed ({exc})")
            continue
        for s in batch:
            try:
                d = raw[s] if isinstance(raw.columns, pd.MultiIndex) else raw
                d = d.dropna()
                if len(d) >= 10 and d["Close"].iloc[-1] >= MIN_PRICE and \
                        (d["Close"] * d["Volume"]).tail(20).mean() >= 0.5 * MIN_DOLLAR_VOL_20D:
                    keep.append(s)
            except Exception:
                pass
    print(f"All-market: {len(keep)} pass the price / liquidity pre-filter")
    return keep or WATCHLIST


# ------------------------- INDICATORS --------------------------------
def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain, loss = delta.clip(lower=0), -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    return 100 - 100 / (1 + avg_gain / avg_loss.replace(0, np.nan))


def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev_h, prev_l, prev_c = high.shift(1), low.shift(1), close.shift(1)
    up_move, down_move = high - prev_h, prev_l - low
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index)
    tr = pd.concat([high - low, (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
    atr_s = tr.ewm(alpha=1 / period, adjust=False).mean().replace(0, np.nan)
    plus_di = 100 * plus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr_s
    minus_di = 100 * minus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr_s
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / period, adjust=False).mean()


def technical_score(df: pd.DataFrame) -> pd.Series:
    """-4 (very bearish) to +4 (very bullish). NaN during warm-up."""
    c = df["close"]
    bull = (c > df["ema20"]) & (df["ema20"] > df["ema50"]) & (df["ema50"] > df["ema100"]) & (df["ema100"] > df["ema200"])
    bear = (c < df["ema20"]) & (df["ema20"] < df["ema50"]) & (df["ema50"] < df["ema100"]) & (df["ema100"] < df["ema200"])
    trend = np.select([bull, bear, c > df["ema200"]], [2, -2, 1], default=-1)

    pullback_buy = (c > df["ema200"]) & (df["rsi"].between(40, 55))
    momentum_cont = bull & (df["adx"] >= MIN_ADX) & (df["rsi"].between(55, 68))
    rsi_s = np.select([df["rsi"] > 75, df["rsi"] < 30, pullback_buy | momentum_cont], [-1, 1, 1], default=0)

    spike = df["vol_ratio"] > 1.5
    vol_s = np.where(spike, np.where(c > c.shift(1), 1, -1), 0)
    score = pd.Series(trend + rsi_s + vol_s, index=df.index)
    warm = pd.Series(np.arange(len(df)) >= WARMUP, index=df.index)
    return score.where(df["ema200"].notna() & df["rsi"].notna() & df["vol_avg20"].notna() & df["adx"].notna() & warm)


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    warm = pd.Series(np.arange(len(df)) >= WARMUP, index=df.index)
    for n in (20, 50, 100, 200):
        df[f"ema{n}"] = df["close"].ewm(span=n, adjust=False).mean()
    df["rsi"] = rsi(df["close"])
    df["adx"] = adx(df, ADX_PERIOD)
    df["vol_avg20"] = df["volume"].rolling(20).mean()
    df["vol_avg5"] = df["volume"].rolling(5).mean()
    df["vol_ratio"] = df["volume"] / df["vol_avg20"]
    df["dollar_vol20"] = (df["close"] * df["volume"]).rolling(20).mean()
    df["liquid"] = (df["close"] >= MIN_PRICE) & (df["dollar_vol20"] >= MIN_DOLLAR_VOL_20D)

    prev_c = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev_c).abs(), (df["low"] - prev_c).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / ATR_PERIOD, adjust=False).mean()
    df["atr_avg20"] = df["atr"].rolling(20).mean()

    res = df["high"].rolling(RESISTANCE_DAYS).max().shift(1)
    df["resistance"] = res
    df["dist_to_res"] = (res - df["close"]) / res
    df["broke"] = df["close"] >= res   # closed at a new 60-day high

    # TREND plan. Below the 60-day high the target IS that high, so a stock sitting right
    # under it gets a poor R:R and is rejected (the COIL route handles those). The measured
    # move is only used once price has actually closed at a new high.
    df["stop"] = df["close"] - ATR_STOP_MULT * df["atr"]
    df["target"] = np.where(df["broke"], df["close"] + BREAKOUT_ATR_MULT * df["atr"], res)
    df["rr"] = (df["target"] - df["close"]) / (df["close"] - df["stop"]).replace(0, np.nan)

    # COIL: uptrend intact + near resistance + volatility/volume/range contraction
    low_n = df["low"].rolling(COIL_RANGE_DAYS).min()
    range_n = df["high"].rolling(COIL_RANGE_DAYS).max() - low_n
    uptrend = (
        (df["close"] > df["ema50"]) & (df["ema50"] > df["ema200"])
        & (df["ema200"] > df["ema200"].shift(20))
    )
    tight_base = (
        df["liquid"]
        & (df["close"] < res) & (df["dist_to_res"] <= PROXIMITY_PCT)
        & (df["atr"] <= df["atr_avg20"] * ATR_CONTRACTION)
        & (df["vol_avg5"] <= df["vol_avg20"] * VOL_DRYUP)
        & (range_n <= COIL_RANGE_ATR * df["atr"])
        & (df["adx"] >= COIL_MIN_ADX)
        & df["rsi"].between(COIL_RSI_MIN, COIL_RSI_MAX)
    )
    df["is_coil"] = uptrend & tight_base & warm
    # Newer listings: no 200-day average yet, so the uptrend test uses the 20/50-day averages.
    young_up = (df["close"] > df["ema20"]) & (df["ema20"] > df["ema50"]) & (df["ema50"] > df["ema50"].shift(10))
    young_ok = pd.Series(np.arange(len(df)) >= YOUNG_MIN_BARS, index=df.index)
    df["is_coil_young"] = young_up & tight_base & young_ok
    df["coil_trigger"] = res * (1 + COIL_TRIGGER_BUFFER)
    df["coil_stop"] = low_n - COIL_STOP_ATR_BUFFER * df["atr"]

    # BUY THE DIP (the market filter and 6-month strength are applied in scan())
    df["is_dip"] = (df["liquid"] & (df["close"] > df["ema200"]) & (df["ema50"] > df["ema200"])
                    & (df["ema200"] > df["ema200"].shift(20)) & (df["atr"] / df["close"] >= DIP_MIN_ATR_PCT)
                    & (rsi(df["close"], 2) < DIP_RSI2) & warm)

    # REVERSAL rules (exactly as tested in research/reversal_research.py)
    vol_r = df["volume"] / df["volume"].rolling(20).mean().shift(1)
    below_hi = 1 - df["close"] / df["high"].rolling(60).max()
    low10 = df["low"].rolling(10).min()
    df["rev_reclaim"] = (below_hi.between(0.10, 0.35) & (df["ema200"] > df["ema200"].shift(20))
                         & (df["close"] > df["ema20"]) & (df["close"].shift(1) <= df["ema20"].shift(1)) & (vol_r >= 1.2))
    df["rev_higher_low"] = ((low10 > df["low"].shift(10).rolling(20).min()) & (below_hi >= 0.10)
                            & (df["close"] > df["high"].shift(1).rolling(10).max()))
    df["rev_stop"] = np.minimum(low10 - 0.25 * df["atr"], df["close"] - 1.0 * df["atr"])

    df["score"] = technical_score(df)

    # Tomorrow's trigger for rev_higher_low (its windows as they will stand tomorrow)
    hi59 = df["high"].rolling(59).max()
    trig, prior = df["high"].rolling(10).max(), df["low"].shift(9).rolling(20).min()
    df["revw_trigger"] = trig.where(df["liquid"] & df["score"].notna() & (df["low"].rolling(9).min() > prior)
                                    & (trig <= 0.9 * hi59))
    df["revw_stop"] = np.minimum(low10 - 0.25 * df["atr"], trig - df["atr"])
    df["revw_prior_low"], df["revw_low9"], df["revw_hi59"] = prior, df["low"].rolling(9).min(), hi59
    return df


def trend_signal(df: pd.DataFrame) -> pd.Series:
    """True on bars that qualify as a TREND buy setup (technicals only, no news)."""
    return (
        df["liquid"]
        & (df["score"] >= BUY_THRESHOLD)
        & (df["adx"] >= MIN_ADX)
        & (df["rr"] >= MIN_RR)
        & (~df["broke"] | (df["vol_ratio"] >= BREAKOUT_MIN_VOL))
    )


def update_trail(pos: dict, high: float, atr: float):
    """Trailing-stop rule shared by the backtest and the live holdings check."""
    pos["high"] = max(pos["high"], high)
    if pos["high"] >= pos["entry"] + TRAIL_AFTER_R * pos["risk"]:
        pos["armed"] = True
    if pos["armed"] and not np.isnan(atr):
        pos["stop"] = max(pos["stop"], pos["high"] - TRAIL_ATR_MULT * atr)


def rr_tier(rr: float) -> str:
    return "4R+" if rr >= 4 else "3R+" if rr >= 3 else "2R+"


# --------------------------- DATA / NEWS ------------------------------
def _clean(df, partial_ok: bool = False) -> pd.DataFrame:
    if df is None or len(df) == 0:
        return pd.DataFrame()
    df = df.rename(columns=str.lower)
    cols = ["open", "high", "low", "close", "volume"]
    if not all(c in df.columns for c in cols):
        return pd.DataFrame()
    df = df[cols].dropna().copy()
    if df.empty:
        return df
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    df.index = df.index.normalize()
    if not partial_ok:
        now = datetime.now(ZoneInfo("America/New_York"))
        if df.index[-1].date() == now.date() and now.weekday() < 5 and (now.hour, now.minute) < (16, 0):
            df = df.iloc[:-1]  # drop today's unfinished candle
    return df


def fetch(symbol: str, partial_ok: bool = False, period: str = "3y") -> pd.DataFrame:
    import yfinance as yf

    return _clean(yf.Ticker(symbol).history(period=period, interval="1d", auto_adjust=True), partial_ok)


def fetch_many(symbols: list[str], period: str = "3y", chunk: int = 40) -> dict:
    """Batch download (far fewer requests than one call per ticker)."""
    import yfinance as yf

    out = {}
    for i in range(0, len(symbols), chunk):
        batch = symbols[i:i + chunk]
        try:
            raw = yf.download(batch, period=period, interval="1d", auto_adjust=True,
                              group_by="ticker", threads=True, progress=False)
        except Exception as exc:
            print(f"  batch download failed ({exc})")
            continue
        for s in batch:
            try:
                if isinstance(raw.columns, pd.MultiIndex):
                    if s not in raw.columns.get_level_values(0):
                        continue
                    d = raw[s]
                else:
                    d = raw if len(batch) == 1 else None
                d = _clean(d) if d is not None else pd.DataFrame()
                if not d.empty:
                    out[s] = d
            except Exception as exc:
                print(f"  {s}: parse error ({exc})")
        if i + chunk < len(symbols):
            time.sleep(1)
    return out


def load_data(symbols: list[str], period: str = "3y") -> dict:
    data = {}
    try:
        data = fetch_many(symbols, period)
    except Exception as exc:
        print(f"Batch download unavailable ({exc}); trying one by one.")
    for s in [s for s in symbols if s not in data][:25]:  # retry stragglers individually
        try:
            d = fetch(s, period=period)
            if not d.empty:
                data[s] = d
        except Exception:
            pass
    return data


def is_market_uptrend() -> bool:
    if not MARKET_SYMBOL or not REQUIRE_MARKET_UPTREND:
        return True
    try:
        last = add_indicators(fetch(MARKET_SYMBOL)).iloc[-1]
        return bool(last["close"] > last["ema200"])
    except Exception as exc:
        print(f"  market regime check failed ({MARKET_SYMBOL}): {exc}")
        return True


def coil_market_ok_series(mkt: pd.DataFrame) -> pd.Series:
    """True on days the broad market is healthy enough for COIL buys. mkt comes from add_indicators()."""
    return (mkt["close"] > mkt["ema50"]) & (mkt["ema50"] > mkt["ema200"])


def is_coil_market_ok() -> bool:
    if not COIL_MARKET_SYMBOL or not COIL_REQUIRE_MARKET:
        return True
    try:
        return bool(coil_market_ok_series(add_indicators(fetch(COIL_MARKET_SYMBOL))).iloc[-1])
    except Exception as exc:
        print(f"  COIL market check failed ({COIL_MARKET_SYMBOL}): {exc}")
        return True


def news_score(symbol: str) -> tuple[float, int]:
    """Average VADER sentiment of recent headlines -> (-1/0/+1, count)."""
    try:
        import yfinance as yf
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

        cutoff = datetime.now(timezone.utc) - timedelta(hours=NEWS_HOURS)
        analyzer, scores = SentimentIntensityAnalyzer(), []
        for item in yf.Ticker(symbol).news or []:
            c = item.get("content", item)
            when = c.get("pubDate") or item.get("providerPublishTime")
            if when is not None:
                ts = (pd.to_datetime(when, unit="s", utc=True) if isinstance(when, (int, float))
                      else pd.to_datetime(when, utc=True))
                if ts < cutoff:
                    continue
            text = f"{c.get('title') or ''}. {c.get('summary') or ''}"
            scores.append(analyzer.polarity_scores(text)["compound"])
        if not scores:
            return 0.0, 0
        avg = sum(scores) / len(scores)
        return (1.0 if avg > 0.2 else -1.0 if avg < -0.2 else 0.0), len(scores)
    except Exception as exc:
        print(f"  news unavailable for {symbol}: {exc}")
        return 0.0, 0


# ---------------------------- STATE / HOLDINGS ------------------------
def load_state() -> dict:
    try:
        state = json.loads(STATE_FILE.read_text())
    except Exception:
        state = {}
    state.setdefault("alerts", {})
    state.setdefault("stops", {})
    return state


def save_state(state: dict, holdings: dict, today: date):
    cutoff = today - timedelta(days=60)
    state["alerts"] = {s: v for s, v in state["alerts"].items() if date.fromisoformat(v["date"]) >= cutoff}
    state["stops"] = {s: v for s, v in state["stops"].items() if s in holdings}
    STATE_FILE.write_text(json.dumps(state, indent=2, sort_keys=True))


def load_holdings() -> tuple[dict, list[str]]:
    if not HOLDINGS_FILE.exists():
        return {}, []
    try:
        raw = json.loads(HOLDINGS_FILE.read_text())
    except Exception as exc:
        return {}, [f"holdings.json is not valid JSON ({exc}); no sell alerts today"]
    holdings, notes = {}, []
    for sym, h in raw.items():
        try:
            entry, stop = float(h["entry"]), float(h["stop"])
            if not 0 < stop < entry:
                raise ValueError("stop must be below entry")
            holdings[sym.upper()] = dict(entry=entry, stop=stop, date=h.get("date"), kind=h.get("kind", "trend"),
                                         shares=h.get("shares"))
        except Exception as exc:
            notes.append(f"holdings.json: {sym} ignored ({exc})")
    return holdings, notes


def recently_alerted(state: dict, sym: str, today: date) -> bool:
    a = state["alerts"].get(sym)
    return bool(a) and (today - date.fromisoformat(a["date"])).days < ALERT_COOLDOWN_DAYS


# ---------------------------- ANALYSIS --------------------------------
def analyze(symbol: str, df: pd.DataFrame, news: float = 0.0) -> dict | None:
    """df must come from add_indicators()."""
    last = df.iloc[-1]
    tech = last["score"]
    young = len(df) < MIN_BARS
    if young:
        tech = 0.0  # no trend score without 200 days of history; COIL only
    elif pd.isna(tech):
        return None

    def size(entry: float, stop: float) -> int:
        risk = entry - stop
        return int(min(RISK_PER_TRADE / risk, MAX_POSITION / entry)) if risk > 0 and entry > 0 else 0

    close, stop, atr = last["close"], last["stop"], last["atr"]
    is_coil = bool(last["is_coil_young"] if young else last["is_coil"])
    trig, cstop = last["coil_trigger"], last["coil_stop"]
    return dict(
        symbol=symbol, close=close, rsi=last["rsi"], adx=last["adx"], vol_ratio=last["vol_ratio"], atr=atr,
        liquid=bool(last["liquid"]), tech=tech, news=news, total=tech + news,
        stop=stop, rr=last["rr"], broke=bool(last["broke"]),
        trend_ok=(not young) and bool(trend_signal(df).iloc[-1]) and (tech + news >= BUY_THRESHOLD),
        young=young, bars=len(df), vol_avg20=float(last["vol_avg20"]) if pd.notna(last["vol_avg20"]) else 0.0,
        asof=df.index[-1].date(),
        shares=size(close, stop), max_entry=close + MAX_CHASE_ATR * atr,
        arm=close + TRAIL_AFTER_R * (close - stop),
        is_coil=is_coil, resistance=last["resistance"], dist_to_res=last["dist_to_res"],
        trigger=trig, coil_stop=cstop,
        coil_shares=size(trig, cstop) if is_coil else 0,
        coil_arm=trig + TRAIL_AFTER_R * (trig - cstop),
        is_rev=(not young) and bool(last["liquid"]) and pd.notna(last["score"])
        and bool(last["rev_reclaim"] or last["rev_higher_low"]),
        rev_rule="pullback reclaims the 20-day" if bool(last["rev_reclaim"]) else "higher low + new 10-day high",
        rev_stop=last["rev_stop"], rev_arm=close + TRAIL_AFTER_R * (close - last["rev_stop"]),
        rev_shares=size(close, last["rev_stop"]),
        revw_trigger=last["revw_trigger"], revw_stop=last["revw_stop"], revw_low9=last["revw_low9"],
        revw_prior_low=last["revw_prior_low"], revw_hi59=last["revw_hi59"],
        revw_dist=(last["revw_trigger"] - close) / atr if not young and atr > 0 else np.nan,
        revw_shares=size(last["revw_trigger"], last["revw_stop"]) if pd.notna(last["revw_trigger"]) else 0,
        is_dip=(not young) and bool(last["is_dip"]), dip_limit=close - DIP_LIMIT_ATR * atr,
        dip_sell=close + (DIP_SELL_ATR - DIP_LIMIT_ATR) * atr, dip_stop=close - (DIP_LIMIT_ATR + DIP_STOP_ATR) * atr,
        dip_shares=size(close - DIP_LIMIT_ATR * atr, close - (DIP_LIMIT_ATR + DIP_STOP_ATR) * atr),
    )


def format_buy(a: dict) -> str:
    return (
        f"BUY {a['symbol']} at next open, limit <= {a['max_entry']:.2f} (skip if it opens higher)\n"
        f"  stop {a['stop']:.2f} | R:R {a['rr']:.1f} ({rr_tier(a['rr'])}) | ~{a['shares']} sh | "
        f"start trailing at {a['arm']:.2f}\n"
        f"  score {a['total']:.0f}, ADX {a['adx']:.0f}, RSI {a['rsi']:.0f}, vol x{a['vol_ratio']:.1f}"
        f"{' | fresh breakout' if a['broke'] else ''}"
        + (f"\n  odds: new 60-day high within {bm.BO_WINDOW} sessions {a['odds']['p_fill']:.0%} | "
           f"+{bm.BO_TARGET_R:.0f}R after that {a['odds']['p_win']:.0%}" if a.get("odds") else "")
        + why_line(a)
        + event_line(a)
    )


def why_line(a: dict) -> str:
    bits = []
    if a.get("rs_pct") is not None:
        bits.append(f"6-month strength: top {max(1, round((1 - a['rs_pct']) * 100))}% of the market")
    if a.get("egap") is not None:
        bits.append(f"earnings gap-up {a['egap']} session{'s' if a['egap'] != 1 else ''} ago")
    return ("\n  " + " | ".join(bits)) if bits else ""


def format_rev(a: dict) -> str:
    risk_pct = (a["close"] - a["rev_stop"]) / a["close"] * 100
    return (
        f"REVERSAL {a['symbol']} ({a['rev_rule']}): buy at next open, limit <= {a['max_entry']:.2f}\n"
        f"  stop {a['rev_stop']:.2f} ({risk_pct:.1f}% below the close) | start trailing at {a['rev_arm']:.2f} | "
        f"{(1 - a['close'] / a['resistance']) * 100 if a['close'] < a['resistance'] else 0:.0f}% under the 60-day high"
        f"\n  weak-market signal: tested +0.27R to +0.52R/trade when SPY was not in an uptrend"
        + event_line(a)
    )


def format_revwatch(a: dict) -> str:
    t = a["revw_trigger"]
    return (
        f"REVERSAL WATCH {a['symbol']}: buy-stop {t + 0.01:.2f}, limit {t + MAX_CHASE_ATR * a['atr']:.2f}, next session only\n"
        f"  now {a['close']:.2f}, {(t / a['close'] - 1) * 100:.1f}% below the trigger | stop {a['revw_stop']:.2f} "
        f"({(t - a['revw_stop']) / t * 100:.1f}% under the trigger)" + event_line(a)
    )


def format_dip(a: dict) -> str:
    lim, sell, stop = a["dip_limit"], a["dip_sell"], a["dip_stop"]
    return (f"BUY THE DIP {a['symbol']}: limit buy {lim:.2f}, next session only (now {a['close']:.2f}) | ~{a['dip_shares']} sh\n"
            f"  if it fills: limit sell {sell:.2f} (+{(sell / lim - 1) * 100:.1f}%), stop {stop:.2f} "
            f"(-{(1 - stop / lim) * 100:.1f}%), sell after {DIP_MAX_DAYS} sessions if neither is hit"
            + why_line({**a, "egap": None}) + event_line(a))


def is_early(a: dict) -> bool:
    """A breakout-watch setup worth buying before it breaks out."""
    o = a.get("odds")
    return bool(a.get("is_coil") and o and o["p_fill"] >= EARLY_MIN_ODDS and a["coil_stop"] < a["close"] < a["trigger"]
                and (a["close"] - a["coil_stop"]) / a["close"] >= EARLY_MIN_STOP)


def format_early(a: dict) -> str:
    risk = a["close"] - a["coil_stop"]
    return (f"EARLY BUY {a['symbol']} (has not broken out yet): buy at next open, only below {a['trigger']:.2f} "
            f"(now {a['close']:.2f}, {a['dist_to_res'] * 100:.1f}% below the 60-day high)\n"
            f"  stop {a['coil_stop']:.2f} ({risk / a['close'] * 100:.1f}% below the close) | "
            f"start trailing at {a['close'] + TRAIL_AFTER_R * risk:.2f}\n"
            f"  odds: breaks out within {bm.BO_WINDOW} sessions {a['odds']['p_fill']:.0%} | "
            f"or wait: buy-stop at {a['trigger']:.2f}. One or the other, not both"
            + event_line(a))


def format_coil(a: dict) -> str:
    risk_pct = (a["trigger"] - a["coil_stop"]) / a["trigger"] * 100
    o = a.get("odds")
    lines = [
        f"BREAKOUT WATCH {a['symbol']}: buy-stop at {a['trigger']:.2f} "
        f"(now {a['close']:.2f}, {a['dist_to_res'] * 100:.1f}% below the 60-day high)",
        f"  stop {a['coil_stop']:.2f} ({risk_pct:.1f}% below the buy-stop) | start trailing at {a['coil_arm']:.2f} | "
        f"cancel if not filled in {COIL_VALID_DAYS} sessions",
    ]
    if o:
        lines.append(f"  odds: breaks out within {bm.BO_WINDOW} sessions {o['p_fill']:.0%} | "
                     f"then +{bm.BO_TARGET_R:.0f}R before the stop {o['p_win']:.0%}")
    ev = event_line(a)
    if ev:
        lines.append(ev.lstrip("\n"))
    if a.get("young"):
        lines.append(f"  new listing ({a['bars']} days of history): no trend score, no odds, rules not backtested on it")
    return "\n".join(lines)


# ---------------------------- HOLDINGS CHECK --------------------------
def holding_status(sym: str, h: dict, df: pd.DataFrame, state: dict) -> dict:
    """Where an open position stands, with the same trailing rule as check_holding (for the app)."""
    last = df.iloc[-1]
    pos = dict(entry=h["entry"], stop=h["stop"], risk=h["entry"] - h["stop"], high=h["entry"], armed=False)
    edate = pd.Timestamp(h["date"]) if h.get("date") else df.index[-1]
    since = df[df.index >= edate]
    stopped = None
    dip = h["kind"] == "dip"
    for ts, row in since.iterrows():
        if row["low"] <= pos["stop"]:
            stopped = str(ts.date())
            break
        if not dip:
            update_trail(pos, row["high"], row["atr"])
    close = float(last["close"])
    sh = h.get("shares")
    return dict(
        symbol=sym, kind=h["kind"], shares=sh, entry=_num(h["entry"]), entry_date=h.get("date"),
        close=_num(close), asof=str(df.index[-1].date()),
        r_now=_num((close - h["entry"]) / pos["risk"], 2),
        pnl=_num((close - h["entry"]) * sh, 0) if sh else None,
        pnl_pct=_num((close / h["entry"] - 1) * 100, 2),
        stop_initial=_num(h["stop"]), stop_now=_num(pos["stop"]), stop_told=_num(state["stops"].get(sym, h["stop"])),
        stop_dist_pct=_num((close - pos["stop"]) / close * 100, 1),
        risk_now=_num((close - pos["stop"]) * sh, 0) if sh else None,
        trailing=bool(pos["armed"]), trail_from=None if dip else _num(h["entry"] + TRAIL_AFTER_R * pos["risk"]),
        sell_limit=_num(dip_target(h)) if dip else None,
        high_since=_num(pos["high"]), sessions_held=max(len(since) - 1, 0), max_sessions=DIP_MAX_DAYS if dip else MAX_HOLD_DAYS,
        stop_hit_on=stopped, score=_num(last["score"], 0),
    )


def dip_target(h: dict) -> float:
    """The limit-sell price of a dip buy (1 ATR; its stop is 3 ATR)."""
    return h["entry"] + (h["entry"] - h["stop"]) * DIP_SELL_ATR / DIP_STOP_ATR


def check_dip(sym: str, h: dict, since: pd.DataFrame):
    tgt, close = dip_target(h), since["close"].iloc[-1]
    tail = f"now {close:.2f} ({(close / h['entry'] - 1) * 100:+.1f}%)"
    for i, (ts, row) in enumerate(since.iterrows()):
        if row["low"] <= h["stop"]:
            return "exit", f"SELL {sym}: stop {h['stop']:.2f} was hit on {ts.date()}. Exit if you are still in it | {tail}", None
        if i and row["high"] >= tgt:
            return "exit", (f"SELL {sym}: reached the sell price {tgt:.2f} on {ts.date()}. If your limit sell filled, "
                            f"remove it from holdings.json; if not, sell | {tail}"), None
    if len(since) - 1 >= DIP_MAX_DAYS:
        return "exit", f"SELL {sym} at the next open: {len(since) - 1} sessions without reaching {tgt:.2f} | {tail}", None
    return None, "", None


def check_holding(sym: str, h: dict, df: pd.DataFrame, news: float, state: dict):
    """Replay the trailing-stop rule since entry. Returns (kind, text, new_stop_or_None).
    kind is 'exit', 'raise' or None."""
    last = df.iloc[-1]
    close, atr = last["close"], last["atr"]
    pos = dict(entry=h["entry"], stop=h["stop"], risk=h["entry"] - h["stop"], high=h["entry"], armed=False)
    edate = pd.Timestamp(h["date"]) if h.get("date") else df.index[-1]
    since = df[df.index >= edate]
    if since.empty:
        since = df.tail(1)
    if h["kind"] == "dip":
        return check_dip(sym, h, since)

    hit = None
    for ts, row in since.iterrows():
        if row["low"] <= pos["stop"]:
            hit = (ts, pos["stop"], row["low"])
            break
        update_trail(pos, row["high"], row["atr"])

    r_now = (close - h["entry"]) / pos["risk"]
    tail = f"now {close:.2f} ({r_now:+.1f}R)"
    bars_held = len(since) - 1
    total = last["score"] + news if not pd.isna(last["score"]) else np.nan

    if hit:
        return "exit", (f"SELL {sym}: stop {hit[1]:.2f} was hit on {hit[0].date()} (low {hit[2]:.2f}). "
                        f"Exit if you are still in it | {tail}"), None
    if h["kind"] != "coil" and not pd.isna(total) and total <= SELL_THRESHOLD:
        return "exit", f"SELL {sym}: trend broken (score {total:.0f}) | {tail}", None
    if bars_held >= MAX_HOLD_DAYS:
        return "exit", f"SELL {sym}: time exit, held {bars_held} sessions | {tail}", None

    told = state["stops"].get(sym, h["stop"])
    if pos["stop"] > told + STOP_RAISE_ATR * atr:
        return "raise", f"RAISE STOP {sym} to {pos['stop']:.2f} (was {told:.2f}) | {tail}", pos["stop"]
    return None, "", None


# ---------------------------- NOTIFY ----------------------------------
def _sessions(a: date, b: date) -> int:
    """Trading sessions (Mon-Fri) from a up to b: 1 = the session after a."""
    return int(np.busday_count(a, b))


def earnings_info(sym: str, asof: date) -> dict | None:
    """Next / last earnings report as seen from the close of `asof` (Yahoo). None if unknown."""
    try:
        import yfinance as yf
        e = yf.Ticker(sym).get_earnings_dates(limit=8)
        if e is None or e.empty:
            return None
        out = {}
        for when, row in e.iterrows():
            when = pd.Timestamp(when)
            when = when.tz_convert("America/New_York") if when.tzinfo else when
            day = when.date()
            if when.hour >= 16:  # after the close: the market reacts the next session
                day = (pd.Timestamp(day) + pd.offsets.BDay(1)).date()
            if day > asof:
                if "next_day" not in out or day < out["next_day"]:
                    out["next_day"], out["next_date"] = day, when.date()
            elif "last_day" not in out or day > out["last_day"]:
                out["last_day"], out["last_date"] = day, when.date()
                sp = row.get("Surprise(%)")
                out["surprise"] = float(sp) if pd.notna(sp) else None
        if "next_day" in out:
            out["to_next"] = _sessions(asof, out["next_day"])
        if "last_day" in out:
            out["since"] = _sessions(out["last_day"], asof)
        return out
    except Exception as exc:
        print(f"  earnings unavailable for {sym}: {exc}")
        return None


def short_interest(symbols: list[str]) -> dict:
    """Latest published short interest per symbol from FINRA: {sym: (shares short, settlement date)}."""
    out = {}
    names = {s.replace("-", "."): s for s in symbols}
    since = (date.today() - timedelta(days=60)).isoformat()
    for i in range(0, len(names), 50):
        batch = list(names)[i:i + 50]
        body = json.dumps({
            "limit": 5000,
            "fields": ["symbolCode", "settlementDate", "currentShortPositionQuantity"],
            "domainFilters": [{"fieldName": "symbolCode", "values": batch}],
            "dateRangeFilters": [{"fieldName": "settlementDate", "startDate": since,
                                  "endDate": date.today().isoformat()}],
        }).encode()
        try:
            req = urllib.request.Request(FINRA_SI, data=body, headers={
                "Content-Type": "application/json", "Accept": "application/json", "User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read()
            for r in (json.loads(raw) if raw.strip() else []):
                sym = names.get(r.get("symbolCode"))
                if sym and (sym not in out or r["settlementDate"] > out[sym][1]):
                    out[sym] = (float(r["currentShortPositionQuantity"] or 0), r["settlementDate"])
        except Exception as exc:
            print(f"  short interest unavailable ({exc})")
    return out


def add_event_data(alerts: list[dict]):
    """Fill a['earn'] and a['dtc'] for the stocks about to be alerted (only those, to stay fast)."""
    if not alerts:
        return
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex:
        earn = dict(ex.map(lambda a: (a["symbol"], earnings_info(a["symbol"], a["asof"])), alerts))
    si = short_interest([a["symbol"] for a in alerts])
    for a in alerts:
        a["earn"] = earn.get(a["symbol"])
        sh = si.get(a["symbol"])
        a["dtc"] = sh[0] / a["vol_avg20"] if sh and a["vol_avg20"] > 0 else None


def earnings_block(a: dict) -> str | None:
    """Why a TREND buy should be skipped for earnings, or None."""
    e = a.get("earn") or {}
    if e.get("to_next") is not None and 1 <= e["to_next"] <= EARNINGS_SKIP_SESSIONS:
        return f"earnings in {e['to_next']} sessions ({e['next_date']})"
    if e.get("since") is not None and e["since"] <= EARNINGS_MISS_SESSIONS and (e.get("surprise") or 0) < 0:
        return f"missed EPS estimates {e['since']} sessions ago ({e['surprise']:+.0f}%)"
    return None


def event_line(a: dict) -> str:
    bits = []
    e = a.get("earn")
    if e and e.get("next_date"):
        bits.append(f"next earnings {e['next_date']} (in {e['to_next']} sessions)")
    elif e is not None:
        bits.append("next earnings date not announced")
    if e and e.get("since") is not None and e.get("surprise") is not None and e["since"] <= 20:
        bits.append(f"last report {e['since']} sessions ago, surprise {e['surprise']:+.0f}%")
    if a.get("dtc") is not None:
        bits.append(f"days to cover {a['dtc']:.1f}{' (lightly shorted)' if a['dtc'] < LOW_DTC else ''}")
    return ("\n  " + " | ".join(bits)) if bits else ""


def notify(title: str, blocks: list[str], high: bool = False) -> bool:
    topic = os.getenv("NTFY_TOPIC")
    if not topic:
        print("(NTFY_TOPIC not set, skipping push)")
        return False
    msgs, cur = [], ""
    for b in blocks:
        if cur and len((cur + "\n\n" + b).encode("utf-8")) > NTFY_MAX_BYTES:
            msgs.append(cur)
            cur = b
        else:
            cur = f"{cur}\n\n{b}" if cur else b
    if cur:
        msgs.append(cur)

    ok = True
    for k, m in enumerate(msgs, 1):
        t = title if len(msgs) == 1 else f"{title} ({k}/{len(msgs)})"
        try:
            req = urllib.request.Request(
                f"https://ntfy.sh/{topic}", data=m.encode("utf-8"),
                headers={"Title": t, "Priority": "high" if high else "default"},
            )
            urllib.request.urlopen(req, timeout=15)
        except Exception as exc:
            print(f"(push failed: {exc})")
            ok = False
    return ok


def _num(v, nd=2):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(v) else round(v, nd)


def setup_json(a: dict, kind: str) -> dict:
    """One setup for latest_scan.json (read by the phone app)."""
    o = a.get("odds") or {}
    e = a.get("earn") or {}
    d = dict(
        symbol=a["symbol"], kind=kind, watchlist=a["symbol"] in WATCHLIST, asof=str(a.get("asof", "")),
        close=_num(a["close"]), adx=_num(a["adx"], 0), rsi=_num(a["rsi"], 0), score=_num(a["total"], 0),
        vol_ratio=_num(a["vol_ratio"], 1), high60=_num(a["resistance"]),
        dist_to_high_pct=_num(a["dist_to_res"] * 100, 1),
        odds_breakout=_num(o.get("p_fill"), 3), odds_2r=_num(o.get("p_win"), 3),
        days_to_cover=_num(a.get("dtc"), 1),
        earnings_next=e.get("next_date"), earnings_in_sessions=e.get("to_next"),
        earnings_since=e.get("since"), earnings_surprise_pct=_num(e.get("surprise"), 1),
        young=bool(a.get("young")), bars=a.get("bars"),
    )
    if a.get("low_odds"):
        d["low_odds"] = True
    if kind == "dip":
        d.update(entry_limit=_num(a["dip_limit"]), sell_limit=_num(a["dip_sell"]), stop=_num(a["dip_stop"]),
                 stop_pct=_num((1 - a["dip_stop"] / a["dip_limit"]) * 100, 1),
                 gain_pct=_num((a["dip_sell"] / a["dip_limit"] - 1) * 100, 1),
                 shares=a["dip_shares"], rs_pct=_num(a.get("rs_pct"), 3), max_sessions=DIP_MAX_DAYS)
    elif kind == "revwatch":
        t = a["revw_trigger"]
        d.update(buy_stop=_num(t + 0.01), entry_limit=_num(t + MAX_CHASE_ATR * a["atr"]), stop=_num(a["revw_stop"]),
                 trail_from=_num(t + TRAIL_AFTER_R * (t - a["revw_stop"])), to_trigger_pct=_num((t / a["close"] - 1) * 100, 1),
                 stop_pct=_num((t - a["revw_stop"]) / t * 100, 1))
    elif kind == "rev":
        d.update(entry_limit=_num(a["max_entry"]), stop=_num(a["rev_stop"]), trail_from=_num(a["rev_arm"]),
                 rule=a["rev_rule"], stop_pct=_num((a["close"] - a["rev_stop"]) / a["close"] * 100, 1))
    elif kind == "buy":
        d.update(entry_limit=_num(a["max_entry"]), stop=_num(a["stop"]), rr=_num(a["rr"], 1),
                 trail_from=_num(a["arm"]), fresh_breakout=bool(a["broke"]),
                 stop_pct=_num((a["close"] - a["stop"]) / a["close"] * 100, 1))
    else:
        d["kind"] = "coil"
        d.update(buy_stop=_num(a["trigger"]), stop=_num(a["coil_stop"]), trail_from=_num(a["coil_arm"]),
                 valid_sessions=COIL_VALID_DAYS, early=kind == "early",
                 stop_pct=_num((a["trigger"] - a["coil_stop"]) / a["trigger"] * 100, 1))
        if kind == "early":
            risk = a["close"] - a["coil_stop"]
            d.update(early_trail_from=_num(a["close"] + TRAIL_AFTER_R * risk), early_stop_pct=_num(risk / a["close"] * 100, 1))
    return d


# ---------------------------- LIVE RESULTS ----------------------------
# Every alert (pushed, qualified-but-not-pushed, and breakouts paused by the market filter) is
# logged, then replayed each scan with the backtest's own entry and exit rules (simulate()), so the
# live numbers are directly comparable with the backtests.
TRACK_DEDUPE_DAYS = 14       # don't log the same symbol + kind again within this many days


def load_track() -> dict:
    try:
        return json.loads(TRACK_FILE.read_text())
    except Exception:
        return {"records": []}


def save_track(track: dict):
    tmp = TRACK_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(track, indent=1, default=str))
    tmp.replace(TRACK_FILE)


def track_new(track: dict, groups: dict, today: date) -> int:
    """groups: {"alert" | "extra" | "paused": [(a, "trend" | "coil"), ...]}. Returns how many were logged."""
    recent = {}
    for r in track["records"]:
        if r["kind"] == "revwatch" and r["status"] in ("expired", "skipped"):
            continue   # a one-day order that never filled can be offered again
        recent[(r["symbol"], r["kind"])] = max(recent.get((r["symbol"], r["kind"]), ""), r["signal_date"])
    n = 0
    for group, items in groups.items():
        for a, kind in items:
            sig = str(a["asof"])
            last = recent.get((a["symbol"], kind))
            if last and (pd.Timestamp(sig) - pd.Timestamp(last)).days < TRACK_DEDUPE_DAYS:
                continue
            o = a.get("odds") or {}
            rec = dict(id=f"{a['symbol']}-{kind}-{sig}", symbol=a["symbol"], kind=kind, group=group,
                       signal_date=sig, logged=today.isoformat(), close=_num(a["close"]), high60=_num(a["resistance"]),
                       p_fill=_num(o.get("p_fill"), 3), p_win=_num(o.get("p_win"), 3), dtc=_num(a.get("dtc"), 1),
                       watchlist=a["symbol"] in WATCHLIST, status="waiting")
            if kind == "dip":
                rec.update(limit=_num(a["dip_limit"], 4), atr=_num(a["atr"], 4))
            elif kind == "revwatch":
                rec.update(trigger=_num(a["revw_trigger"] + 0.01, 4), stop=_num(a["revw_stop"], 4), valid=1,
                           max_entry=_num(a["revw_trigger"] + MAX_CHASE_ATR * a["atr"], 4))
            elif kind == "rev":
                rec.update(stop=_num(a["rev_stop"], 4), max_entry=_num(a["max_entry"], 4), rule=a["rev_rule"])
            elif kind == "early":
                rec.update(stop=_num(a["coil_stop"], 4), max_entry=_num(a["trigger"], 4))
            elif kind == "trend":
                rec.update(stop=_num(a["stop"], 4), max_entry=_num(a["max_entry"], 4),
                           target=_num(a["close"] + a["rr"] * (a["close"] - a["stop"]), 4))
            else:
                rec.update(trigger=_num(a["trigger"], 4), stop=_num(a["coil_stop"], 4))
            track["records"].append(rec)
            recent[(a["symbol"], kind)] = sig
            n += 1
    return n


def replay_dip(rec: dict, o, h, l, c, dates):
    """Limit buy on the first session, then limit sell / stop / time exit (as in research/dip_live_check.py)."""
    if l[0] > rec["limit"]:
        rec.update(status="expired", reason="limit buy not reached", exit_date=dates[0])
        return
    slip = SLIPPAGE_BPS / 10000.0
    e, atr = min(o[0], rec["limit"]), rec["atr"]
    risk, stop, tgt = DIP_STOP_ATR * atr, e - DIP_STOP_ATR * atr, e + DIP_SELL_ATR * atr
    rec.update(entry_date=dates[0], entry=_num(e * (1 + slip), 4), risk=_num(risk, 4), stop=_num(stop, 4),
               target=_num(tgt, 4), stop_now=_num(stop, 4))
    for i in range(len(c)):
        px, why = None, None
        if i > DIP_MAX_DAYS:
            px, why = o[i], "time exit"
        elif l[i] <= stop:
            px, why = (min(o[i], stop) if i else stop), "stop"
        elif i and h[i] >= tgt:
            px, why = max(o[i], tgt), "sold at the limit"
        if px is not None:
            rec.update(status="closed", exit_date=dates[i], exit_reason=why,
                       r=_num((px * (1 - slip) - e * (1 + slip)) / risk, 2))
            return
    rec.update(status="open", r=_num((c[-1] - e * (1 + slip)) / risk, 2))


def track_replay(rec: dict, df: pd.DataFrame):
    """Recompute one record from its signal date with the backtest rules. df from add_indicators()."""
    after = df[df.index > pd.Timestamp(rec["signal_date"])]
    o, h, l, c = (after[k].to_numpy() for k in ("open", "high", "low", "close"))
    atr, score = after["atr"].to_numpy(), after["score"].to_numpy()
    dates = [str(x.date()) for x in after.index]
    slip = SLIPPAGE_BPS / 10000.0
    n = len(after)
    rec["bars_since"] = n
    # did it make a new 60-day high within the odds window? (what "breakout odds" predicts)
    if rec.get("high60") is not None:
        w = h[:bm.BO_WINDOW]
        rec["new_high"] = bool((w > rec["high60"]).any()) if (len(w) == bm.BO_WINDOW or (w > rec["high60"]).any()) else None
    if n == 0:
        return
    if rec["kind"] == "dip":
        return replay_dip(rec, o, h, l, c, dates)
    i0 = None
    if rec["kind"] == "rev":
        if not (rec["stop"] < o[0] <= rec["max_entry"]):
            rec.update(status="skipped", reason="opened above the buy limit" if o[0] > rec["max_entry"]
                       else "opened below the stop", exit_date=dates[0])
            return
        i0, entry, risk = 0, o[0] * (1 + slip), rec["close"] - rec["stop"]
    elif rec["kind"] == "early":
        if not (rec["stop"] < o[0] < rec["max_entry"]):
            rec.update(status="skipped", reason="opened above the buy limit" if o[0] >= rec["max_entry"]
                       else "opened below the stop", exit_date=dates[0])
            return
        i0, entry, risk = 0, o[0] * (1 + slip), o[0] - rec["stop"]
    elif rec["kind"] == "trend":
        if not (rec["stop"] < o[0] < rec["target"] and o[0] <= rec["max_entry"]):
            rec.update(status="skipped", reason="opened above the buy limit" if o[0] > rec["max_entry"]
                       else "opened outside the stop / target range", exit_date=dates[0])
            return
        i0, entry, risk = 0, o[0] * (1 + slip), rec["close"] - rec["stop"]
    else:
        valid = rec.get("valid", COIL_VALID_DAYS)
        for i in range(min(n, valid)):
            if h[i] >= rec["trigger"]:
                if o[i] > rec.get("max_entry", np.inf):
                    rec.update(status="skipped", reason="opened above the buy limit", exit_date=dates[i])
                    return
                fill = max(o[i], rec["trigger"]) * (1 + slip)
                if rec["stop"] < fill:
                    i0, entry, risk = i, fill, rec["trigger"] - rec["stop"]
                break
        if i0 is None:
            if n >= valid:
                rec.update(status="expired", exit_date=dates[valid - 1],
                           reason="trigger not reached" if valid == 1 else f"no breakout within {valid} sessions")
            return
    if risk <= 0:
        rec.update(status="skipped", reason="no risk")
        return
    pos = dict(entry=entry, stop=rec["stop"], risk=risk, high=entry, armed=False)
    plan_entry = entry if rec["kind"] in ("trend", "rev", "early") else rec["trigger"]
    target2 = plan_entry + bm.BO_TARGET_R * risk
    rec.update(entry_date=dates[i0], entry=_num(entry, 4), risk=_num(risk, 4))
    hit2, stopped_first = False, False
    for i in range(i0, n):
        if not hit2 and not stopped_first:
            if l[i] <= rec["stop"]:
                stopped_first = True
            elif h[i] >= target2:
                hit2 = True
        exit_px, why = None, None
        if i > i0 and rec["kind"] == "trend" and score[i - 1] <= SELL_THRESHOLD:
            exit_px, why = o[i] * (1 - slip), "trend broken"
        elif l[i] <= pos["stop"]:
            exit_px, why = min(o[i], pos["stop"]) * (1 - slip), "trailing stop" if pos["armed"] else "stop"
        elif i - i0 >= MAX_HOLD_DAYS:
            exit_px, why = c[i] * (1 - slip), "time exit"
        if exit_px is not None:
            rec.update(status="closed", exit_date=dates[i], exit_reason=why, r=_num((exit_px - entry) / risk, 2),
                       hit_2r=hit2, max_r=_num((pos["high"] - entry) / risk, 2))
            return
        update_trail(pos, h[i], atr[i])
    rec.update(status="open", r=_num((c[-1] - entry) / risk, 2), stop_now=_num(pos["stop"], 4),
               hit_2r=hit2, max_r=_num((pos["high"] - entry) / risk, 2))


def track_update(track: dict, data: dict) -> list[str]:
    """Replay every record that isn't finished. Returns notes."""
    live = [r for r in track["records"] if r["status"] in ("waiting", "open")]
    need = sorted({r["symbol"] for r in live} - set(data))
    extra = load_data(need) if need else {}
    notes = []
    for r in live:
        raw = data.get(r["symbol"])
        if raw is None or raw.empty:
            raw = extra.get(r["symbol"])
        if raw is None or raw.empty:
            notes.append(f"live results: no prices for {r['symbol']}")
            continue
        try:
            track_replay(r, add_indicators(raw))
        except Exception as exc:
            notes.append(f"live results: {r['symbol']} not updated ({exc})")
    return notes


def track_summary(track: dict) -> dict:
    """Numbers for the app's Results tab."""
    recs = track["records"]

    def stats(rs):
        done = [r for r in rs if r["status"] == "closed"]
        filled = [r for r in rs if r["status"] in ("open", "closed")]
        settled = [r for r in rs if r["status"] in ("open", "closed", "expired", "skipped")]
        a = np.array([r["r"] for r in done], float)
        win, loss = a[a > 0].sum(), -a[a < 0].sum()
        return dict(signals=len(rs), filled=len(filled), open=sum(r["status"] == "open" for r in rs),
                    waiting=sum(r["status"] == "waiting" for r in rs), closed=len(done),
                    fill_rate=_num(len(filled) / len(settled), 3) if settled else None,
                    win_rate=_num((a > 0).mean(), 3) if len(a) else None,
                    avg_r=_num(a.mean(), 2) if len(a) else None,
                    total_r=_num(a.sum(), 1) if len(a) else None,
                    pf=_num(win / loss, 2) if loss > 0 else None,
                    hit_2r=_num(np.mean([r["hit_2r"] for r in filled if r.get("hit_2r") is not None]), 3)
                    if filled else None)

    def calib(rs):
        k = [r for r in rs if r.get("p_fill") is not None and r.get("new_high") is not None]
        if not k:
            return None
        return dict(n=len(k), predicted=_num(np.mean([r["p_fill"] for r in k]), 3),
                    actual=_num(np.mean([r["new_high"] for r in k]), 3))

    groups = {
        "TREND buys (pushed)": [r for r in recs if r["kind"] == "trend" and r["group"] == "alert"],
        "TREND, qualified not pushed": [r for r in recs if r["kind"] == "trend" and r["group"] == "extra"],
        "Buy the dip": [r for r in recs if r["kind"] == "dip"],
        "Early buys, before the breakout": [r for r in recs if r["kind"] == "early"],
        "Breakouts (pushed)": [r for r in recs if r["kind"] == "coil" and r["group"] == "alert"],
        "Breakouts, qualified not pushed": [r for r in recs if r["kind"] == "coil" and r["group"] == "extra"],
        "Breakouts paused by market filter": [r for r in recs if r["kind"] == "coil" and r["group"] == "paused"],
        "Reversal watch, buy-stop during market hours": [r for r in recs if r["kind"] == "revwatch" and r["group"] == "alert"],
        "Reversal watch, calm market (not sent)": [r for r in recs if r["kind"] == "revwatch" and r["group"] != "alert"],
        "Reversals (pushed)": [r for r in recs if r["kind"] == "rev" and r["group"] == "alert"],
        "Reversals, qualified not pushed": [r for r in recs if r["kind"] == "rev" and r["group"] == "extra"],
    }
    tr_odds = [r for r in recs if r["kind"] == "trend" and r.get("p_fill") is not None]
    bands = {"breakout odds 50%+": [r for r in tr_odds if r["p_fill"] >= 0.5],
             "breakout odds 30-50%": [r for r in tr_odds if 0.3 <= r["p_fill"] < 0.5],
             "breakout odds under 30%": [r for r in tr_odds if r["p_fill"] < 0.3],
             "no odds": [r for r in recs if r["kind"] == "trend" and r.get("p_fill") is None]}
    return dict(
        since=min((r["signal_date"] for r in recs), default=None),
        groups={k: stats(v) for k, v in groups.items() if v},
        trend_by_odds={k: stats(v) for k, v in bands.items() if v},
        calibration={k: calib(v) for k, v in (("TREND", [r for r in recs if r["kind"] == "trend"]),
                                              ("Breakouts", [r for r in recs if r["kind"] == "coil"]))},
        backtest=dict(trend=dict(win_rate=0.30, avg_r=0.12, pf=1.19), coil=dict(win_rate=0.47, avg_r=0.15, pf=1.31),
                      rev=dict(win_rate=0.55, avg_r=0.39, pf=2.10), revwatch=dict(win_rate=0.73, avg_r=0.67, pf=4.12),
                      revwatch_calm=dict(win_rate=0.30, avg_r=-0.15, pf=0.76),
                      dip=dict(win_rate=0.72, avg_r=0.08, pf=1.46), early=dict(win_rate=0.38, avg_r=0.12, pf=1.20)),
        records=sorted(recs, key=lambda r: (r["signal_date"], r["symbol"]), reverse=True)[:150],
    )


def write_latest(**k):
    """Save the whole scan (not only what fit in the push) for the phone app."""
    spy = k["spy"]
    out = dict(
        generated_at=datetime.now(ZoneInfo("UTC")).isoformat(timespec="seconds"),
        data_date=k["data_date"], universe=k["universe"], scanned=k["scanned"],
        pushed=k["pushed"],
        market=dict(reversals_allowed=k.get("rev_on"), spy_range=_num(spy_range(spy), 4), reversal_min_range=REV_MIN_SPY_RANGE,
                    symbol=COIL_MARKET_SYMBOL, breakouts_allowed=k["coil_mkt_ok"], buys_allowed=k["mkt_ok"],
                    close=_num(spy["close"]) if spy is not None else None,
                    avg50=_num(spy["ema50"]) if spy is not None else None,
                    avg200=_num(spy["ema200"]) if spy is not None else None),
        dips=[setup_json(a, "dip") for a in k.get("dips", [])],
        more_dips=[setup_json(a, "dip") for a in k.get("more_dips", [])],
        buys=[setup_json(a, "buy") for a in k["buys"]],
        breakouts=[setup_json(a, "early" if is_early(a) else "coil") for a in k["coils"]],
        more_buys=[setup_json(a, "buy") for a in k["more_buys"]],
        more_breakouts=[setup_json(a, "early" if is_early(a) else "coil") for a in k["more_coils"]],
        reversals=[setup_json(a, "rev") for a in k.get("revs", [])],
        more_reversals=[setup_json(a, "rev") for a in k.get("more_revs", [])],
        paused_breakouts=[setup_json(a, "coil") for a in k["paused"]],
        reversal_watch=[setup_json(a, "revwatch") for a in k.get("revw", [])],
        more_reversal_watch=[setup_json(a, "revwatch") for a in k.get("more_revw", [])],
        reversal_live=k.get("rev_live", []), reversal_hits=k.get("rev_hits"),
        position_alerts=k["exits"] + k["raises"],
        positions=k.get("positions", []),
        skipped_for_earnings=k["skipped_earn"],
        recently_alerted=k["recent"], notes=k["notes"],
        track=k.get("track"),
    )
    tmp = LATEST_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1, default=str))
    tmp.replace(LATEST_FILE)
    print(f"Saved {LATEST_FILE.name}")


# ---------------------------- REVERSAL WATCH --------------------------
def pick_rev_watch(cands: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """(pushed tonight, also qualified, everything the market-hours check follows). Closest to the trigger first."""
    c = sorted((a for a in cands if a["revw_shares"] >= 1 and 0 <= a["revw_dist"] < REV_LIVE_ATR), key=lambda a: a["revw_dist"])
    near = [a for a in c if a["revw_dist"] < REV_WATCH_ATR]
    live = [dict(symbol=a["symbol"], close=_num(a["close"], 4), trigger=_num(a["revw_trigger"], 4), atr=_num(a["atr"], 4),
                 low9=_num(a["revw_low9"], 4), prior_low=_num(a["revw_prior_low"], 4), hi59=_num(a["revw_hi59"], 4)) for a in c]
    return near[:MAX_REV_WATCH], near[MAX_REV_WATCH:], live


def spy_range(spy_last) -> float | None:
    """SPY's average daily range as a share of its price; None without data."""
    return float(spy_last["atr"] / spy_last["close"]) if spy_last is not None else None


def reversals_on(spy_last) -> bool:
    r = spy_range(spy_last)
    return r is not None and r >= REV_MIN_SPY_RANGE


def load_latest() -> dict:
    try:
        return json.loads(LATEST_FILE.read_text())
    except Exception:
        return {}


def rev_hit(w: dict, bars: pd.DataFrame) -> dict | None:
    """Is the reversal happening right now? w = one reversal_live entry, bars = today's bars so far."""
    px, hi, lo, atr = float(bars["close"].iloc[-1]), float(bars["high"].max()), float(bars["low"].min()), w["atr"]
    if not 0.7 < px / w["close"] < 1.4:      # split overnight or bad data
        return None
    low = min(w["low9"], lo)
    limit = w["trigger"] + MAX_CHASE_ATR * atr
    if not (w["trigger"] < px <= limit and low > w["prior_low"] and px <= 0.9 * max(w["hi59"], hi)):
        return None
    stop = min(low - 0.25 * atr, px - atr)
    return dict(symbol=w["symbol"], price=_num(px), trigger=_num(w["trigger"]), entry_limit=_num(limit), stop=_num(stop),
                stop_pct=_num((px - stop) / px * 100, 1), trail_from=_num(px + TRAIL_AFTER_R * (px - stop)),
                shares=int(min(RISK_PER_TRADE / (px - stop), MAX_POSITION / px)))


def watch_reversals():
    """Run during market hours: push stocks from last night's list that are crossing their trigger now."""
    import yfinance as yf

    now = datetime.now(ZoneInfo("America/New_York"))
    if now.weekday() > 4 or not REV_LIVE_HOURS[0] <= (now.hour, now.minute) <= REV_LIVE_HOURS[1]:
        print(f"{now:%a %H:%M} New York: outside the check window")
        return
    latest = load_latest()
    live = latest.get("reversal_live") or []
    today = now.date().isoformat()
    hits = latest.get("reversal_hits") or {}
    done = hits.get("items", []) if hits.get("date") == today else []
    if not live or len(done) >= MAX_REV_HITS:
        print("Nothing to check (no reversals close to their trigger, or today's alert limit reached)")
        return
    prev = _clean(yf.Ticker(COIL_MARKET_SYMBOL).history(period="10d", interval="1d"))
    if prev.empty or str(prev.index[-1].date()) != latest.get("data_date"):
        print(f"The list is from {latest.get('data_date')}, not the last session; skipped")
        return
    syms = [w["symbol"] for w in live]
    raw = yf.download(syms, period="1d", interval="5m", auto_adjust=False, group_by="ticker", threads=True, progress=False)
    seen, new, age, checked = {h["symbol"] for h in done}, [], None, 0
    for w in live:
        if w["symbol"] in seen or w["symbol"] not in raw.columns.get_level_values(0):
            continue
        b = raw[w["symbol"]].rename(columns=str.lower).dropna(subset=["close"])
        if b.empty:
            continue
        # no price in 25 minutes = holiday, early close or a halt
        age = (pd.Timestamp(now) - b.index[-1].tz_convert("America/New_York")).total_seconds() / 60
        if age > 25:
            continue
        checked += 1
        hit = rev_hit(w, b)
        if hit:
            new.append(hit | {"time": f"{now:%H:%M}"})
    new = new[:MAX_REV_HITS - len(done)]
    print(f"{now:%H:%M} New York: {checked} of {len(live)} checked, {len(new)} new: {', '.join(h['symbol'] for h in new)}")
    if not new:
        return
    blocks = [f"REVERSAL NOW {h['symbol']} at {h['price']:.2f}, crossed its 10-day high {h['trigger']:.2f}\n"
              f"  buy up to {h['entry_limit']:.2f} | stop {h['stop']:.2f} ({h['stop_pct']:.1f}% below) | ~{h['shares']} sh | "
              f"start trailing at {h['trail_from']:.2f}" for h in new]
    blocks.append("Prices can be a few minutes old. If your buy-stop already filled, you're in: don't buy twice. "
                  "In testing about half of the crossings did not hold as a full signal at the close, so use the stop. Alerts only, not advice.")
    if notify(f"Reversal now: {', '.join(h['symbol'] for h in new)}", blocks, high=True):
        latest["reversal_hits"] = dict(date=today, items=done + new)
        LATEST_FILE.write_text(json.dumps(latest, indent=1, default=str))


def refresh_rev_watch(universe_mode: str):
    """Rebuild only tomorrow's reversal watch inside latest_scan.json. No push."""
    today, state, (holdings, _) = datetime.now(ZoneInfo("America/New_York")).date(), load_state(), load_holdings()
    spy = add_indicators(fetch(COIL_MARKET_SYMBOL))
    cands, latest = [], load_latest()
    # Yahoo sometimes drops the newest day for a while: then keep the existing list and only re-mark it
    stale = str(spy.index[-1].date()) < (latest.get("data_date") or "")
    if stale:
        print(f"Yahoo only has prices up to {spy.index[-1].date()}; keeping the list from {latest['data_date']}")
    elif not bool(coil_market_ok_series(spy).iloc[-1]):
        latest_dips = {x["symbol"] for x in load_latest().get("dips", [])}
        for sym, raw in load_data(get_universe(universe_mode)).items():
            if len(raw) < MIN_BARS or sym in holdings or sym in latest_dips or recently_alerted(state, sym, today):
                continue
            a = analyze(sym, add_indicators(raw))
            if a and not a["is_rev"]:
                cands.append(a)
    near, more, live = pick_rev_watch(cands)
    add_event_data(near + more)
    on = reversals_on(spy.iloc[-1])
    if not on:
        live = []
        for a in near + more:
            a["low_odds"] = True
    for x in latest.get("reversals", []) + latest.get("more_reversals", []):
        x["low_odds"] = not on and not x["rule"].startswith("pullback")
    latest.setdefault("market", {}).update(reversals_allowed=on, spy_range=_num(spy_range(spy.iloc[-1]), 4),
                                           reversal_min_range=REV_MIN_SPY_RANGE)
    print(f"SPY daily range {spy_range(spy.iloc[-1]):.2%} (needs {REV_MIN_SPY_RANGE:.2%}): reversals {'ON' if on else 'OFF'}")
    if stale:
        for x in latest.get("reversal_watch", []) + latest.get("more_reversal_watch", []):
            x["low_odds"] = not on
        if not on:
            latest["reversal_live"] = []
        LATEST_FILE.write_text(json.dumps(latest, indent=1, default=str))
        return
    latest.update(data_date=str(spy.index[-1].date()), reversal_live=live,
                  reversal_watch=[setup_json(a, "revwatch") for a in near],
                  more_reversal_watch=[setup_json(a, "revwatch") for a in more])
    LATEST_FILE.write_text(json.dumps(latest, indent=1, default=str))
    print(f"{len(near)} on the list, {len(more)} more, {len(live)} followed\n\n" + "\n\n".join(format_revwatch(a) for a in near))


# ---------------------------- SCAN ------------------------------------
def market_rs(data: dict) -> dict:
    """{symbol: percentile (0-1) of its 6-month return among every stock scanned}."""
    r = {}
    for s, d in data.items():
        if d is not None and len(d) > 127:
            r[s] = d["close"].iloc[-1] / d["close"].iloc[-127] - 1
    return pd.Series(r).rank(pct=True).to_dict() if len(r) >= 200 else {}


def recent_earnings_days(sessions: int = EGAP_SESSIONS + 12) -> dict:
    """{symbol: set of report dates} for the last few weeks, from Nasdaq's earnings calendar."""
    hdr = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
           "Chrome/120 Safari/537.36", "Accept": "application/json, text/plain, */*",
           "Origin": "https://www.nasdaq.com", "Referer": "https://www.nasdaq.com/"}
    days = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=sessions)

    def one(d):
        try:
            req = urllib.request.Request(NASDAQ_EARNINGS + d.date().isoformat(), headers=hdr)
            with urllib.request.urlopen(req, timeout=20) as r:
                rows = (json.loads(r.read()).get("data") or {}).get("rows") or []
            return d, [(x.get("symbol") or "").strip().replace("/", "-") for x in rows]
        except Exception:
            return d, None
    from concurrent.futures import ThreadPoolExecutor
    out, failed = {}, 0
    with ThreadPoolExecutor(6) as ex:
        for d, syms in ex.map(one, days):
            if syms is None:
                failed += 1
            for sym in syms or []:
                out.setdefault(sym, set()).add(d)
    if failed:
        print(f"  earnings calendar: {failed}/{len(days)} days unavailable")
    return out


def earnings_gap_ago(df: pd.DataFrame, report_days: set) -> int | None:
    """Sessions since the latest earnings gap-up within EGAP_SESSIONS (0 = today), else None.
    Reaction day = the report day (before the open) or the session after (after the close)."""
    if not report_days or len(df) < 25:
        return None
    d = df.tail(EGAP_SESSIONS + 21)
    gap = d["open"] / d["close"].shift(1) - 1
    vol_r = d["volume"] / d["volume"].rolling(20).mean().shift(1)
    rep_days = d.index.isin(pd.DatetimeIndex(sorted(report_days)))
    react = rep_days | np.r_[False, rep_days[:-1]]
    hit = (gap >= EGAP_MIN) & (d["close"] >= d["open"]) & (vol_r >= EGAP_VOL) & react
    hit = hit.tail(EGAP_SESSIONS).to_numpy()
    idx = np.flatnonzero(hit)
    return int(len(hit) - 1 - idx[-1]) if len(idx) else None


def scan(universe_mode: str = DEFAULT_UNIVERSE, preview: bool = False):
    """preview: no push, nothing remembered; only latest_scan.json is written."""
    today = datetime.now(ZoneInfo("America/New_York")).date()
    state = load_state()
    rev_hits = load_latest().get("reversal_hits") or {}
    if rev_hits.get("date") == today.isoformat():
        for h in rev_hits["items"]:   # already sent during market hours: same cooldown as any other alert
            state["alerts"][h["symbol"]] = {"kind": "rev", "date": today.isoformat()}
    else:
        rev_hits = None
    holdings, notes = load_holdings()
    mkt_ok = is_market_uptrend()
    model = bm.load_model()
    spy_df = None
    try:
        spy_df = add_indicators(fetch(COIL_MARKET_SYMBOL))
    except Exception as exc:
        print(f"  {COIL_MARKET_SYMBOL} download failed: {exc}")
    if not COIL_REQUIRE_MARKET or spy_df is None or spy_df.empty:
        coil_mkt_ok = True
    else:
        coil_mkt_ok = bool(coil_market_ok_series(spy_df).iloc[-1])
    rev_on = spy_df is not None and not spy_df.empty and reversals_on(spy_df.iloc[-1])
    if model is None:
        notes.append("No breakout_model.json yet, so alerts show no odds (run the workflow with train)")
    if not coil_mkt_ok:
        m = spy_df.iloc[-1]
        notes.append(f"Market filter: {COIL_MARKET_SYMBOL} {m['close']:.2f}, 50-day avg {m['ema50']:.2f}, "
                     f"200-day avg {m['ema200']:.2f}. Breakout-watch alerts need price > 50-day > 200-day, "
                     f"so they are paused; the best setups are listed in this alert for information. "
                     + (f"REVERSAL alerts (stocks turning up from a pullback) are active instead." if rev_on else
                        f"REVERSAL alerts are off too, because {COIL_MARKET_SYMBOL}'s average daily range is "
                        f"{m['atr'] / m['close']:.2%} and they lost money in testing below {REV_MIN_SPY_RANGE:.2%} (only the rarer "
                        f"20-day reclaim is still sent)."))
    if MARKET_SYMBOL and REQUIRE_MARKET_UPTREND and not mkt_ok:
        notes.append(f"Market filter: {MARKET_SYMBOL} below 200 EMA (buys suppressed)")

    spy_date = str(spy_df.index[-1].date()) if spy_df is not None and not spy_df.empty else None
    try:
        prev_date = json.loads(LATEST_FILE.read_text()).get("data_date")
    except Exception:
        prev_date = None
    if spy_date and prev_date and spy_date < prev_date:
        print(f"Yahoo returned prices up to {spy_date}, older than the last scan's {prev_date}. "
              "Nothing sent or saved; run again later.")
        return

    last_watch = {}
    if prev_date and spy_date and prev_date < spy_date:
        last_watch = {x["symbol"]: x["buy_stop"] for x in load_latest().get("reversal_watch", []) if not x.get("low_odds")}

    symbols = list(dict.fromkeys(get_universe(universe_mode) + WATCHLIST + list(holdings)))
    data = load_data(symbols)

    buys, coils, exits, raises, recent, paused, positions, revs = [], [], [], [], [], [], [], []
    new_alerts, new_stops = {}, {}
    dips, revw = [], []
    dip_mkt_ok = spy_df is not None and not spy_df.empty and bool(spy_df["close"].iloc[-1] > spy_df["ema200"].iloc[-1])

    for sym in symbols:
        raw = data.get(sym)
        if raw is None or raw.empty:
            notes.append(f"{sym}: no data from Yahoo")
            continue
        if len(raw) < YOUNG_MIN_BARS:
            notes.append(f"{sym}: only {len(raw)} bars of history, needs {YOUNG_MIN_BARS}")
            continue
        df = add_indicators(raw)
        mine = sym in WATCHLIST or sym in holdings   # news + detailed output only for these
        news, n = news_score(sym) if mine else (0.0, 0)
        a = analyze(sym, df, news)
        if a is None:
            notes.append(f"{sym}: indicators not ready")
            continue
        if sym in last_watch and df["high"].iloc[-1] >= last_watch[sym]:
            # last night's buy-stop was reached: treat it as bought, don't offer it again for the cooldown
            state["alerts"][sym] = {"kind": "rev", "date": today.isoformat()}
        a["odds"] = None
        if model is not None and not a["young"]:
            d = bm.add_features(df, spy_df)
            if bool(d["cand"].iloc[-1]):
                a["odds"] = bm.predict(model, d.iloc[[-1]]).iloc[0].to_dict()
        if mine:
            o = a["odds"]
            if o:
                print(f"        odds: breakout {o['p_fill']:.0%}, +2R {o['p_win']:.0%}")
            print(f"{sym:<7}{a['close']:>9.2f} ADX {a['adx']:>2.0f} RSI {a['rsi']:>3.0f} score {a['total']:>2.0f} "
                  f"R:R {a['rr']:.1f} ({n} headlines){' [TREND]' if a['trend_ok'] else ''}"
                  f"{' [COIL]' if a['is_coil'] else ''}{' [new listing, COIL only]' if a['young'] else ''}")

        # --- positions you hold: sell / trailing-stop alerts ---
        if sym in holdings:
            try:
                positions.append(holding_status(sym, holdings[sym], df, state))
            except Exception as exc:
                notes.append(f"{sym}: position status failed ({exc})")
            kind, text, new_stop = check_holding(sym, holdings[sym], df, news, state)
            if kind == "exit":
                exits.append(text)
            elif kind == "raise":
                raises.append(text)
                new_stops[sym] = new_stop
            continue

        # --- new setups ---
        if not a["liquid"]:
            if sym in WATCHLIST:
                notes.append(f"{sym}: below the price / liquidity filter")
            continue
        old = recently_alerted(state, sym, today)
        if a["is_dip"] and dip_mkt_ok and a["dip_shares"] >= 1 and not (old and state["alerts"][sym].get("kind") == "dip"):
            dips.append(a)
        if old:
            if a["trend_ok"] or a["is_coil"] or (a["is_rev"] and not coil_mkt_ok):
                recent.append(sym)
            continue
        if not coil_mkt_ok and not a["is_rev"]:
            revw.append(a)

        if not mkt_ok:
            if a["is_rev"] and not coil_mkt_ok and a["rev_shares"] >= 1:
                revs.append(a)
                new_alerts[sym] = {"kind": "rev", "date": today.isoformat()}
            continue
        if a["trend_ok"] and a["shares"] >= 1:
            buys.append(a)
            new_alerts[sym] = {"kind": "trend", "date": today.isoformat()}
        elif a["is_coil"] and coil_mkt_ok and a["news"] >= 0 and a["coil_shares"] >= 1:
            # the COIL rule picks the alerts; the odds model (if trained) adds probabilities to each
            coils.append(a)
            new_alerts[sym] = {"kind": "coil", "date": today.isoformat()}
        elif a["is_coil"] and not coil_mkt_ok and a["news"] >= 0 and a["coil_shares"] >= 1:
            paused.append(a)  # shown for information, not recorded, so it can alert once the market recovers
        elif a["is_rev"] and not coil_mkt_ok and a["rev_shares"] >= 1:
            revs.append(a)
            new_alerts[sym] = {"kind": "rev", "date": today.isoformat()}
        elif a["is_coil"] or a["total"] >= BUY_THRESHOLD:
            why = ("market filter" if a["is_coil"] and not coil_mkt_ok
                   else "negative news" if a["is_coil"] and a["news"] < 0 else "R:R / ADX / size filter")
            if sym in WATCHLIST:
                notes.append(f"{sym}: looked interesting but skipped ({why})")

    # ---- build the message ----
    # Watchlist names first, then the closest / best setups; extras are listed by ticker only and
    # not recorded, so they can still alert on a later day.
    # Ranking, from research/ranking_research.py (held-out 2023-12 .. 2026-12, real exits, whole market):
    # TREND by breakout odds: top third +0.31R/trade, bottom third +0.01R; trades with no odds +0.10R.
    # (Higher reward:risk was WORSE: +0.07R top third vs +0.20R bottom third.)
    # COIL: no ranking separated better from worse trades, so the most likely to trigger come first.
    def by_breakout_odds(x):
        o = x.get("odds")
        return (x["symbol"] not in WATCHLIST, o is None, -(o["p_fill"] if o else 0), x["dist_to_res"])

    def coil_rank(x):  # early buys first, then lightly shorted, then breakout odds
        return (x["symbol"] not in WATCHLIST, not is_early(x), not (x.get("dtc") is not None and x["dtc"] < LOW_DTC),
                *by_breakout_odds(x)[1:])

    rs_rank = market_rs(data) if universe_mode == "all" else {}
    for a in dips:
        a["rs_pct"] = rs_rank.get(a["symbol"])
    dips = sorted((a for a in dips if a["rs_pct"] is None or a["rs_pct"] >= DIP_MIN_RS), key=lambda a: -(a["rs_pct"] or 0))
    more_dips, dips = dips[MAX_DIP_ALERTS:], dips[:MAX_DIP_ALERTS]
    # one plan per stock: a pushed dip buy replaces any other new-setup alert on the same stock
    dip_syms = {a["symbol"] for a in dips}
    buys, coils, revs = ([a for a in g if a["symbol"] not in dip_syms] for g in (buys, coils, revs))
    recent = [x for x in recent if x not in dip_syms]
    for x in dip_syms:
        new_alerts[x] = {"kind": "dip", "date": today.isoformat()}
    calm_revs = [] if rev_on else [a for a in revs if not a["rev_rule"].startswith("pullback")]
    calm = {a["symbol"] for a in calm_revs}
    revs = [a for a in revs if a["symbol"] not in calm]
    for x in calm:
        new_alerts.pop(x, None)
    revw, more_revw, rev_live = pick_rev_watch([a for a in revw if a["symbol"] not in dip_syms | set(new_alerts)])
    if not rev_on:
        rev_live = []       # also turns the market-hours check off
        for a in calm_revs + revw + more_revw:
            a["low_odds"] = True
    add_event_data(buys + coils + paused + revs + calm_revs + dips + more_dips + revw + more_revw)
    skipped_earn = []
    for a in list(buys):
        why = earnings_block(a)
        if why:
            buys.remove(a)
            new_alerts.pop(a["symbol"], None)
            skipped_earn.append(f"{a['symbol']}: {why}")
    if skipped_earn:
        more = f"; +{len(skipped_earn) - 10} more" if len(skipped_earn) > 10 else ""
        notes.insert(0, "TREND buys skipped for earnings: " + "; ".join(skipped_earn[:10]) + more)
    buys.sort(key=by_breakout_odds)
    coils.sort(key=coil_rank)
    report_days = recent_earnings_days() if buys else {}
    for a in buys:
        a["rs_pct"] = rs_rank.get(a["symbol"])
        a["egap"] = earnings_gap_ago(data[a["symbol"]], report_days.get(a["symbol"], set()))

    def trend_pick(a):
        odds_ok = bool(a.get("odds")) and a["odds"]["p_fill"] >= TREND_MIN_ODDS
        rs_ok = a["rs_pct"] is None or a["rs_pct"] >= TREND_MIN_RS   # unknown outside --universe all
        return (odds_ok or a["egap"] is not None) and rs_ok and (PUSH_FRESH_BREAKOUTS or not a["broke"])
    low_odds = [a for a in buys if not trend_pick(a)]
    buys = [a for a in buys if trend_pick(a)]
    buys.sort(key=lambda x: (x["symbol"] not in WATCHLIST, -(x.get("rs_pct") or 0)))
    more_buys, buys = buys[MAX_BUY_ALERTS:], buys[:MAX_BUY_ALERTS]
    more_coils, coils = coils[MAX_COIL_ALERTS:], coils[:MAX_COIL_ALERTS]
    # reversals: watchlist first, then the reclaim rule (stronger in testing), then smallest stop distance
    revs.sort(key=lambda x: (x["symbol"] not in WATCHLIST, not bool(x["rev_rule"].startswith("pullback")),
                             (x["close"] - x["rev_stop"]) / x["close"]))
    more_revs, revs = revs[MAX_REV_ALERTS:], revs[:MAX_REV_ALERTS]
    for a in more_buys + low_odds + more_coils + more_revs:
        new_alerts.pop(a["symbol"], None)
    blocks = exits + raises
    early = [a for a in coils if is_early(a)]
    blocks += [format_dip(a) for a in dips]
    if more_dips:
        blocks.append("Also qualified (BUY THE DIP): " + ", ".join(a["symbol"] for a in more_dips))
    blocks += [format_early(a) for a in early]
    blocks += [format_buy(a) for a in buys]
    blocks += [format_coil(a) for a in coils if a not in early]
    if revw and rev_on:
        blocks.append("REVERSAL WATCH for the next session. Each needs a stop-limit BUY order, good for the day, so it only "
                      "fills while the market is open and only if the price gets there. You'll also get an alert during "
                      "market hours when one crosses.")
        blocks += [format_revwatch(a) for a in revw]
    if more_revw and rev_on:
        blocks.append("Also close to a reversal: " + ", ".join(a["symbol"] for a in more_revw))
    blocks += [format_rev(a) for a in revs]
    if more_revs:
        blocks.append("Also qualified (REVERSAL): " + ", ".join(a["symbol"] for a in more_revs))
    if more_buys:
        blocks.append("Also qualified (BUY): " + ", ".join(a["symbol"] for a in more_buys))
    if low_odds:
        more = f" +{len(low_odds) - 15} more" if len(low_odds) > 15 else ""
        blocks.append(f"TREND setups not pushed (already broken out, low breakout odds with no recent earnings gap-up, "
                      f"or not in the market's strongest 30% over 6 months; about a third as profitable in "
                      f"testing): " + ", ".join(a["symbol"] for a in low_odds[:15]) + more)
    if more_coils:
        blocks.append("Also qualified (BREAKOUT WATCH): " + ", ".join(a["symbol"] for a in more_coils))
    if paused:
        paused.sort(key=coil_rank)

        def brief(a):
            o = a.get("odds")
            odds = f" breakout {o['p_fill']:.0%} / +2R {o['p_win']:.0%}" if o else ""
            dtc = f", days to cover {a['dtc']:.1f}" if a.get("dtc") is not None else ""
            e = a.get("earn") or {}
            earn = f", earnings in {e['to_next']} sessions" if e.get("to_next") is not None and e["to_next"] <= 12 else ""
            return (f"  {a['symbol']}: buy-stop {a['trigger']:.2f}, stop {a['coil_stop']:.2f} "
                    f"({(a['trigger'] - a['coil_stop']) / a['trigger'] * 100:.1f}%),{odds}{dtc}{earn}")
        blocks.append(f"BREAKOUT WATCH paused by the market filter ({len(paused)} setups). Information only, "
                      f"weaker odds in this market historically; best {min(len(paused), 10)}:\n"
                      + "\n".join(brief(a) for a in paused[:10]))

    extras = []
    if recent:
        extras.append("Already alerted recently, not repeated: " + ", ".join(recent))
    if notes:
        extras.append("Notes:\n" + "\n".join(notes[:8]) + (f"\n(+{len(notes) - 8} more)" if len(notes) > 8 else ""))

    title = (f"{len(dips)} dip buy, {len(early)} early buy, {len(buys)} trend buy, {len(coils) - len(early)} breakout watch, " + (f"{len(revw)} reversal watch, " if revw and rev_on else "") + (f"{len(revs)} reversal, " if revs else "")
             + f"{len(exits) + len(raises)} position alert(s)")
    if blocks:
        footer = ("After a buy: add it to holdings.json to get SELL / RAISE STOP alerts. "
                  "After you sell: remove it. Alerts only, not advice.")
        body = blocks + extras + [footer]
        print("\n" + "\n\n".join(body))
        ok = False if preview else notify(title, body, high=True)
    else:
        body = ["No new setups today."] + extras
        print("\n" + "\n\n".join(body))
        ok = notify("No new setups", body) if SEND_EMPTY and not preview else False

    track_summary_ = None
    try:
        track = load_track()
        notes += track_update(track, data)   # first, so finished one-day orders don't block new ones
        logged = track_new(track, {"alert": [(a, "trend") for a in buys] + [(a, "coil") for a in coils]
                                   + [(a, "rev") for a in revs] + [(a, "early") for a in early]
                                   + [(a, "dip") for a in dips] + [(a, "revwatch") for a in revw if rev_on],
                                   "extra": [(a, "trend") for a in more_buys + low_odds] + [(a, "coil") for a in more_coils] + [(a, "dip") for a in more_dips]
                                   + [(a, "rev") for a in more_revs + calm_revs],
                                   "paused": [(a, "coil") for a in paused] + [(a, "revwatch") for a in revw if not rev_on]}, today)
        if not preview:
            save_track(track)
        track_summary_ = track_summary(track)
        print(f"Live results: logged {logged} new signals, {len(track['records'])} tracked")
    except Exception as exc:  # tracking must never stop the alerts
        print(f"(live results not updated: {exc})")
    try:
        write_latest(track=track_summary_, spy=spy_df.iloc[-1] if spy_df is not None and not spy_df.empty else None,
                     data_date=spy_date or max((str(a.get("asof")) for a in buys + coils + paused), default=None),
                     positions=positions,
                     universe=universe_mode, scanned=len(symbols), pushed=bool(ok),
                     coil_mkt_ok=coil_mkt_ok, mkt_ok=mkt_ok, buys=buys, coils=coils, more_buys=more_buys + low_odds,
                     revs=revs, more_revs=more_revs + calm_revs, rev_on=rev_on, dips=dips, more_dips=more_dips,
                     revw=revw, more_revw=more_revw, rev_live=rev_live, rev_hits=rev_hits,
                     more_coils=more_coils, paused=paused, exits=exits, raises=raises,
                     skipped_earn=skipped_earn, recent=recent, notes=notes)
    except Exception as exc:  # the app file must never stop alerts from being recorded
        print(f"(could not save {LATEST_FILE.name}: {exc})")

    if ok:  # only remember alerts that actually reached your phone
        state["alerts"].update(new_alerts)
        state["stops"].update(new_stops)
        for sym, h in holdings.items():
            state["stops"].setdefault(sym, h["stop"])
        save_state(state, holdings, today)


# ---------------------------- BACKTEST --------------------------------
def simulate(df: pd.DataFrame):
    """df comes from add_indicators(). Signals use the prior close.
    TREND: enter at next open (skipped if gapped > MAX_CHASE_ATR above the close).
    COIL : buy-stop at resistance, live for COIL_VALID_DAYS; fills at max(open, trigger).
    Exits: stop (checked first if stop and target share a bar), trailing stop after +1R,
    score <= SELL_THRESHOLD (TREND only), or MAX_HOLD_DAYS. Open trades are marked at the last close."""
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    score, stp, tgt, atr = (df[k].values for k in ("score", "stop", "target", "atr"))
    coil, ctrig, cstop = (df[k].values for k in ("is_coil", "coil_trigger", "coil_stop"))
    tsig = trend_signal(df).values
    slip = SLIPPAGE_BPS / 10000.0
    idx = df.index

    trades, pos, pending = [], None, None

    dv = df["dollar_vol20"].values

    def close_trade(px: float, i: int, still_open: bool = False):
        trades.append(dict(kind=pos["kind"], r=(px - pos["entry"]) / pos["risk"],
                           entry_date=idx[pos["i0"]], exit_date=idx[i], open=still_open,
                           dollar_vol=dv[pos["i0"] - 1], risk_pct=pos["risk"] / pos["entry"]))

    for i in range(1, len(df)):
        p, entered = i - 1, False

        if pos is None:
            if tsig[p] and stp[p] < o[i] < tgt[p] and o[i] <= c[p] + MAX_CHASE_ATR * atr[p]:
                entry = o[i] * (1 + slip)
                # risk = the planned risk (signal close minus stop), the same figure live position sizing uses
                pos = dict(kind="trend", entry=entry, stop=stp[p], risk=c[p] - stp[p],
                           i0=i, high=entry, armed=False)
                pending, entered = None, True
            elif coil[p] and pending is None:
                pending = dict(trigger=ctrig[p], stop=cstop[p], expires=i + COIL_VALID_DAYS - 1)

        if pos is None and pending is not None:
            if i > pending["expires"]:
                pending = None
            elif h[i] >= pending["trigger"]:
                fill = max(o[i], pending["trigger"]) * (1 + slip)
                if pending["stop"] < fill:
                    pos = dict(kind="coil", entry=fill, stop=pending["stop"],
                               risk=pending["trigger"] - pending["stop"], i0=i, high=fill, armed=False)
                    entered = True
                pending = None

        if pos is None:
            continue

        exit_px = None
        if not entered and pos["kind"] == "trend" and score[i - 1] <= SELL_THRESHOLD:
            exit_px = o[i] * (1 - slip)
        elif l[i] <= pos["stop"]:
            exit_px = min(o[i], pos["stop"]) * (1 - slip)
        elif i - pos["i0"] >= MAX_HOLD_DAYS:
            exit_px = c[i] * (1 - slip)

        if exit_px is None:
            update_trail(pos, h[i], atr[i])
            continue
        if pos["risk"] > 0:
            close_trade(exit_px, i)
        pos = None

    if pos is not None and pos["risk"] > 0:
        close_trade(c[-1], len(df) - 1, still_open=True)
    return trades


def summarize(rs: list[float]) -> str:
    if not rs:
        return "no trades"
    arr = np.array(rs)
    wins, losses = arr[arr > 0].sum(), abs(arr[arr < 0].sum())
    pf = f"{wins / losses:.2f}" if losses > 0 else "n/a"
    avg_w = arr[arr > 0].mean() if (arr > 0).any() else 0.0
    avg_l = arr[arr < 0].mean() if (arr < 0).any() else 0.0
    return (f"{len(arr)} trades, win {(arr > 0).mean():.0%}, avg {arr.mean():+.2f}R "
            f"(${arr.mean() * RISK_PER_TRADE:+.0f} at ${RISK_PER_TRADE:.0f} risk), "
            f"avg win {avg_w:+.2f}R / loss {avg_l:+.2f}R, profit factor {pf}")


def backtest(universe_mode: str = DEFAULT_UNIVERSE):
    symbols = get_universe(universe_mode)
    watch_mode = universe_mode == "watchlist"
    print(f"Universe={universe_mode} ({len(symbols)} symbols) | MIN_RR={MIN_RR}, MIN_ADX={MIN_ADX}, "
          f"slippage={SLIPPAGE_BPS}bps | technicals only, no news, no fees\n")
    data = load_data(symbols + ([COIL_MARKET_SYMBOL] if COIL_REQUIRE_MARKET else []), period="5y")
    coil_mkt = None
    if COIL_REQUIRE_MARKET and COIL_MARKET_SYMBOL in data:
        coil_mkt = coil_market_ok_series(add_indicators(data[COIL_MARKET_SYMBOL]))
    if watch_mode:
        print(f"{'Symbol':<8}{'Trend#':>7}{'avgR':>7}{'Coil#':>7}{'avgR':>7}{'Win%':>7}")

    trades_all, tested = [], 0
    for sym in symbols:
        raw = data.get(sym)
        if raw is None or len(raw) < MIN_BARS:
            if watch_mode:
                print(f"{sym:<8} skipped (no data or < {MIN_BARS} bars)")
            continue
        df = add_indicators(raw)
        if coil_mkt is not None:
            df["is_coil"] = df["is_coil"] & coil_mkt.reindex(df.index).ffill().fillna(False).astype(bool)
        if df["score"].dropna().empty:
            continue
        tested += 1
        trades = simulate(df)
        trades_all += trades
        if watch_mode:
            tr = [t["r"] for t in trades if t["kind"] == "trend"]
            cr = [t["r"] for t in trades if t["kind"] == "coil"]
            allr = np.array(tr + cr)
            f = lambda x: f"{np.mean(x):+.2f}" if x else "-"
            win = f"{(allr > 0).mean():.0%}" if len(allr) else "-"
            print(f"{sym:<8}{len(tr):>7}{f(tr):>7}{len(cr):>7}{f(cr):>7}{win:>7}")

    print(f"\nTested {tested} symbols.")
    for k in ("trend", "coil"):
        print(f"{k.upper():<6}: {summarize([t['r'] for t in trades_all if t['kind'] == k])}")
    print(f"ALL   : {summarize([t['r'] for t in trades_all])}")
    if trades_all:
        last = max(t["exit_date"] for t in trades_all)
        recent = [t["r"] for t in trades_all if t["entry_date"] >= last - pd.Timedelta(days=365)]
        print(f"Last 12 months of trades: {summarize(recent)}")
        print("By 20-day dollar volume at entry (a rough proxy for company size):")
        for lo, hi, lab in ((0, 1e8, "< $100M/day"), (1e8, 5e8, "$100M-500M/day"), (5e8, np.inf, "> $500M/day")):
            print(f"  {lab:<15}: {summarize([t['r'] for t in trades_all if lo <= t['dollar_vol'] < hi])}")
        capped = np.mean([t["risk_pct"] < RISK_PER_TRADE / MAX_POSITION for t in trades_all])
        if capped > 0.05:
            print(f"Note: on {capped:.0%} of trades MAX_POSITION (${MAX_POSITION:.0f}) would cap the size, "
                  f"so less than ${RISK_PER_TRADE:.0f} would really be at risk.")
        n_open = sum(t["open"] for t in trades_all)
        if n_open:
            print(f"({n_open} trade(s) still open, marked at the last close)")
    print("\nR = multiples of the initial risk (1R = entry minus stop). A positive avg R with a profit "
          "factor well above 1 across many trades is what you want. Thresholds were tuned on this same "
          "history and index lists carry survivorship bias, so treat results as optimistic.")


def train_model(universe_mode: str = "all"):
    symbols = get_universe(universe_mode)
    data = load_data(symbols + [COIL_MARKET_SYMBOL], period="10y")
    spy = data.pop(COIL_MARKET_SYMBOL, None)
    spy_df = add_indicators(spy) if spy is not None else None
    bm.train(data, spy_df, add_indicators, MIN_BARS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true", help="scan without pushing or remembering anything")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--train", action="store_true", help="fit breakout_model.json (use with --universe all)")
    ap.add_argument("--universe", choices=["watchlist", "sp500", "nasdaq100", "all"], default=DEFAULT_UNIVERSE)
    ap.add_argument("--watch-reversals", action="store_true", help="market-hours check of last night's reversal list")
    ap.add_argument("--refresh-reversals", action="store_true", help="rebuild the reversal list only, no push")
    args = ap.parse_args()
    if args.watch_reversals:
        watch_reversals()
    elif args.refresh_reversals:
        refresh_rev_watch(args.universe)
    elif args.train:
        train_model(args.universe)
    elif args.backtest:
        backtest(args.universe)
    else:
        scan(args.universe, preview=args.preview)
