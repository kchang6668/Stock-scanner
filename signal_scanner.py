"""
Signal scanner v3: confirmed-uptrend momentum/pullbacks (TREND) + pre-breakout coils (COIL).
Does NOT place trades. Sends alerts to your iPhone via ntfy; you place orders in
Wealthsimple. US tickers plain, TSX with .TO (e.g. SHOP.TO). Needs Python 3.10+.

Setup:
    pip install yfinance pandas numpy vaderSentiment lxml html5lib
    Install the free "ntfy" iPhone app, subscribe to a secret topic, then:
    export NTFY_TOPIC="your-secret-topic-name"

Usage (run after the close; orders are for the next session):
    python signal_scanner.py                  # scan WATCHLIST and push alerts
    python signal_scanner.py --backtest       # backtest WATCHLIST
    python signal_scanner.py --universe sp500 # backtest/scan broad S&P 500 universe
"""
import argparse
import os
import urllib.request
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

# ----------------------------- CONFIG ---------------------------------
WATCHLIST = ["AAPL", "MSFT", "NVDA", "AVGO", "MRNA", "CBRS", "SNDK", "MU", "AMD", "INTC", "TSLA", "NFLX", "HOOD", "SEZL"]
HOLDINGS = []                  # tickers you own -> SELL alerts
BUY_THRESHOLD = 3
SELL_THRESHOLD = -2
NEWS_HOURS = 48
WARMUP = 200                   # bars ignored while EMAs/ADX stabilize
MIN_BARS = 260                 # skip tickers with less history than this

# Broad universe & point-in-time liquidity filters (eliminates selection bias)
DEFAULT_UNIVERSE = "watchlist" # "watchlist", "sp500", or "nasdaq100"
MIN_PRICE = 10.0               # point-in-time prior close >= $10
MIN_DOLLAR_VOL_20D = 50_000_000 # point-in-time 20d avg dollar volume >= $50M

MARKET_SYMBOL = "QQQ"
REQUIRE_MARKET_UPTREND = False # True = suppress ALL buys when MARKET_SYMBOL < 200 EMA
ADX_PERIOD = 14
MIN_ADX = 20.0                 # TREND needs ADX >= this

# TREND risk/reward
MIN_RR = 1.75                  # lowered slightly since trail lets winners run
ATR_PERIOD = 14
ATR_STOP_MULT = 1.5
RESISTANCE_DAYS = 60
BREAKOUT_ATR_MULT = 3.5        # projected breakout room when near 60d highs
NEAR_HIGH_ATR = 1.5            # treat as breakout candidate if within 1.5 ATR of 60d high
MAX_CHASE_ATR = 0.5            # skip TREND buy if next open > close + 0.5 ATR

# COIL (pre-breakout) parameters - relaxed to capture genuine tight bases
PROXIMITY_PCT = 0.04           # within 4% of 60-day high
ATR_CONTRACTION = 0.95         # ATR <= 95% of its 20-day average
VOL_DRYUP = 0.95               # 5-day avg volume <= 95% of 20-day avg
COIL_RANGE_DAYS = 10
COIL_RANGE_ATR = 3.5           # 10-day high-low range <= 3.5 ATR (tight base)
COIL_MIN_ADX = 10.0            # ADX naturally dips during tight consolidations
COIL_RSI_MIN, COIL_RSI_MAX = 45, 70
COIL_TRIGGER_BUFFER = 0.001    # buy-stop 0.1% above resistance
COIL_STOP_ATR_BUFFER = 0.5     # stop = coil low - 0.5 ATR
COIL_TARGET_R = 3.0
COIL_VALID_DAYS = 5            # cancel the buy-stop if unfilled after this many sessions

# Exit management (backtest; use the same logic by hand live)
TRAIL_ATR_MULT = 3.0           # trailing stop = highest high - 3 ATR
TRAIL_AFTER_R = 1.0            # trailing arms once price is +1R
USE_FIXED_TARGET = False       # False = let winners run on the trail (target only used for R:R filter)
MAX_HOLD_DAYS = 40

# Account & sizing (CAD for Wealthsimple; US tickers converted via USDCAD=X)
ACCOUNT_CURRENCY = "CAD"
RISK_PER_TRADE = 50.0
MAX_POSITION = 2500.0
BACKTEST_RISK_PCT = 0.01
SLIPPAGE_BPS = 5.0
FEE_PER_TRADE = 0.0
SEND_EMPTY = True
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

    # Point-in-time liquidity flag (strictly causal up to bar i)
    df["liquid"] = (df["close"] >= MIN_PRICE) & (df["dollar_vol20"] >= MIN_DOLLAR_VOL_20D)

    prev_c = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev_c).abs(), (df["low"] - prev_c).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / ATR_PERIOD, adjust=False).mean()
    df["atr_avg20"] = df["atr"].rolling(20).mean()

    res = df["high"].rolling(RESISTANCE_DAYS).max().shift(1)
    df["resistance"] = res
    df["dist_to_res"] = (res - df["close"]) / res

    # TREND plan: if already at or within NEAR_HIGH_ATR of 60d high, project breakout room
    df["stop"] = df["close"] - ATR_STOP_MULT * df["atr"]
    near_or_above_res = df["close"] >= (res - NEAR_HIGH_ATR * df["atr"])
    df["target"] = np.where(near_or_above_res, df["close"] + BREAKOUT_ATR_MULT * df["atr"], res)
    df["rr"] = (df["target"] - df["close"]) / (df["close"] - df["stop"]).replace(0, np.nan)

    # COIL: uptrend intact + near resistance + volatility/volume/range contraction
    low_n = df["low"].rolling(COIL_RANGE_DAYS).min()
    range_n = df["high"].rolling(COIL_RANGE_DAYS).max() - low_n
    uptrend = (
        (df["close"] > df["ema50"]) & (df["ema50"] > df["ema200"])
        & (df["ema200"] > df["ema200"].shift(20))
    )
    df["is_coil"] = (
        uptrend
        & df["liquid"]
        & (df["close"] < res) & (df["dist_to_res"] <= PROXIMITY_PCT)
        & (df["atr"] <= df["atr_avg20"] * ATR_CONTRACTION)
        & (df["vol_avg5"] <= df["vol_avg20"] * VOL_DRYUP)
        & (range_n <= COIL_RANGE_ATR * df["atr"])
        & (df["adx"] >= COIL_MIN_ADX)
        & df["rsi"].between(COIL_RSI_MIN, COIL_RSI_MAX)
        & warm
    )
    df["coil_trigger"] = res * (1 + COIL_TRIGGER_BUFFER)
    df["coil_stop"] = low_n - COIL_STOP_ATR_BUFFER * df["atr"]
    df["coil_target"] = df["coil_trigger"] + COIL_TARGET_R * (df["coil_trigger"] - df["coil_stop"])
    return df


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


def rr_tier(rr: float) -> str:
    return "4R+" if rr >= 4 else "3R+" if rr >= 3 else "2R+" if rr >= 2 else "1.75R+"


# --------------------------- DATA / NEWS ------------------------------
def fetch(symbol: str, partial_ok: bool = False) -> pd.DataFrame:
    import yfinance as yf

    df = yf.Ticker(symbol).history(period="3y", interval="1d", auto_adjust=True)
    if df.empty:
        return df
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna()
    if not partial_ok and not df.empty:
        now = datetime.now(ZoneInfo("America/New_York"))  # NYSE and TSX share hours
        if df.index[-1].date() == now.date() and now.weekday() < 5 and (now.hour, now.minute) < (16, 0):
            df = df.iloc[:-1]  # drop today's unfinished candle
    return df


_FX_CACHE: dict = {}


def get_fx_to_account(symbol: str) -> float:
    if ACCOUNT_CURRENCY.upper() != "CAD" or symbol.upper().endswith(".TO"):
        return 1.0
    if "USDCAD" not in _FX_CACHE:
        rate = 1.38  # fallback
        try:
            fx = fetch("USDCAD=X", partial_ok=True)
            if not fx.empty and fx["close"].iloc[-1] > 0:
                rate = float(fx["close"].iloc[-1])
        except Exception:
            pass
        _FX_CACHE["USDCAD"] = rate
    return _FX_CACHE["USDCAD"]


def is_market_uptrend() -> bool:
    if not MARKET_SYMBOL or not REQUIRE_MARKET_UPTREND:
        return True
    try:
        last = add_indicators(fetch(MARKET_SYMBOL)).iloc[-1]
        return bool(last["close"] > last["ema200"])
    except Exception as exc:
        print(f"  market regime check failed ({MARKET_SYMBOL}): {exc}")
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


# ---------------------------- ANALYSIS --------------------------------
def analyze(symbol: str, raw: pd.DataFrame, news: float = 0.0) -> dict | None:
    if len(raw) < MIN_BARS:
        return None
    df = add_indicators(raw)
    tech = technical_score(df).iloc[-1]
    if pd.isna(tech):
        return None
    last = df.iloc[-1]
    fx = get_fx_to_account(symbol)

    def size(entry: float, stop: float) -> int:
        risk, val = (entry - stop) * fx, entry * fx
        return int(min(RISK_PER_TRADE / risk, MAX_POSITION / val)) if risk > 0 and val > 0 else 0

    is_coil = bool(last["is_coil"])
    return dict(
        symbol=symbol, close=last["close"], rsi=last["rsi"], adx=last["adx"], vol_ratio=last["vol_ratio"],
        liquid=bool(last["liquid"]), tech=tech, news=news, total=tech + news,
        stop=last["stop"], target=last["target"], rr=last["rr"],
        shares=size(last["close"], last["stop"]),
        max_entry=last["close"] + MAX_CHASE_ATR * last["atr"],
        is_coil=is_coil, resistance=last["resistance"], dist_to_res=last["dist_to_res"],
        trigger=last["coil_trigger"], coil_stop=last["coil_stop"], coil_target=last["coil_target"],
        coil_shares=size(last["coil_trigger"], last["coil_stop"]) if is_coil else 0,
    )


def format_buy(a: dict) -> str:
    return (
        f"TREND BUY {a['symbol']} ~{a['close']:.2f} (skip if open > {a['max_entry']:.2f}) | "
        f"stop {a['stop']:.2f} | R:R {a['rr']:.1f} ({rr_tier(a['rr'])}) | ~{a['shares']} sh | "
        f"score {a['total']:.0f} (ADX {a['adx']:.0f}, RSI {a['rsi']:.0f}, vol x{a['vol_ratio']:.1f})"
    )


def format_coil(a: dict) -> str:
    return (
        f"COIL BUY-STOP {a['symbol']} @ {a['trigger']:.2f} ({a['dist_to_res'] * 100:.1f}% below res "
        f"{a['resistance']:.2f}) | stop {a['coil_stop']:.2f} | 3R {a['coil_target']:.2f} | "
        f"~{a['coil_shares']} sh | cancel if unfilled in {COIL_VALID_DAYS} sessions "
        f"(ADX {a['adx']:.0f}, RSI {a['rsi']:.0f})"
    )


def notify(title: str, body: str, high: bool = False):
    topic = os.getenv("NTFY_TOPIC")
    if not topic:
        print("(NTFY_TOPIC not set, skipping push)")
        return
    try:
        req = urllib.request.Request(
            f"https://ntfy.sh/{topic}", data=body.encode("utf-8"),
            headers={"Title": title, "Priority": "high" if high else "default"},
        )
        urllib.request.urlopen(req, timeout=15)
    except Exception as exc:
        print(f"(push failed: {exc})")


def scan(universe_mode: str = DEFAULT_UNIVERSE):
    buys, sells, coils, notes = [], [], [], []
    mkt_ok = is_market_uptrend()
    if MARKET_SYMBOL and REQUIRE_MARKET_UPTREND and not mkt_ok:
        notes.append(f"Market filter: {MARKET_SYMBOL} below 200 EMA (buys suppressed)")

    symbols = dict.fromkeys(get_universe(universe_mode) + HOLDINGS)
    for sym in symbols:
        try:
            raw = fetch(sym)
            news, n = news_score(sym) if universe_mode == "watchlist" else (0.0, 0)
            a = analyze(sym, raw, news)
        except Exception as exc:
            notes.append(f"{sym}: data error ({exc})")
            continue
        if a is None:
            notes.append(f"{sym}: not enough history (<{MIN_BARS} bars)")
            continue

        if universe_mode == "watchlist":
            print(f"{sym:<8}{a['close']:>9.2f} ADX {a['adx']:>2.0f} RSI {a['rsi']:>3.0f} tech {a['tech']:>2.0f} "
                  f"news {a['news']:>2.0f} total {a['total']:>2.0f} R:R {a['rr']:.1f} ({n} headlines)"
                  f"{' [COIL]' if a['is_coil'] else ''}")

        held = sym in HOLDINGS
        if held and a["total"] <= SELL_THRESHOLD:
            sells.append(f"SELL {sym} ~{a['close']:.2f} | score {a['total']:.0f}")
            continue
        if held or not a["liquid"]:
            continue

        trend_buy = False
        if a["tech"] >= BUY_THRESHOLD and a["total"] >= BUY_THRESHOLD:
            if not mkt_ok:
                notes.append(f"{sym}: trend signal skipped ({MARKET_SYMBOL} below 200 EMA)")
            elif a["adx"] < MIN_ADX:
                notes.append(f"{sym}: trend score {a['total']:.0f} skipped (ADX {a['adx']:.1f} < {MIN_ADX})")
            elif a["rr"] >= MIN_RR and a["shares"] >= 1:
                buys.append(a)
                trend_buy = True
            else:
                notes.append(f"{sym}: trend score {a['total']:.0f} skipped (R:R {a['rr']:.1f} < {MIN_RR} or 0 sh)")

        if a["is_coil"] and not trend_buy:
            if not mkt_ok:
                notes.append(f"{sym}: coil skipped ({MARKET_SYMBOL} below 200 EMA)")
            elif a["news"] < 0:
                notes.append(f"{sym}: coil skipped (negative news)")
            elif a["coil_shares"] < 1:
                notes.append(f"{sym}: coil skipped (0 shares at risk budget)")
            else:
                coils.append(a)

    lines = ([format_buy(a) for a in sorted(buys, key=lambda x: -x["rr"])] + sells
             + [format_coil(a) for a in sorted(coils, key=lambda x: x["dist_to_res"])])
    if lines:
        body = "\n".join(lines) + "\n\nPlace orders for the next session and set your stop. Alerts only, not advice."
        print("\n" + body)
        notify(f"{len(buys)} trend, {len(coils)} coil, {len(sells)} sell", body,
               high=any(a["rr"] >= 3 for a in buys) or bool(sells) or bool(coils))
    else:
        body = "No setups or coils meet the rules today." + ("\n" + "\n".join(notes[:15]) if notes else "")
        print("\n" + body)
        if SEND_EMPTY:
            notify("No setups today", body)


# ---------------------------- BACKTEST --------------------------------
def simulate(raw: pd.DataFrame):
    """Signals use the prior close.
    TREND: enter at next open (skipped if gapped > MAX_CHASE_ATR above the close).
    COIL : buy-stop at resistance, live for COIL_VALID_DAYS; fills at max(open, trigger).
    Exits: stop (checked first if stop and target share a bar), trailing stop after +1R,
    score <= SELL_THRESHOLD (TREND), optional fixed target, or MAX_HOLD_DAYS."""
    df = add_indicators(raw)
    df["score"] = technical_score(df)
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    score, adx_v, stp, tgt, rr, atr = (df[k].values for k in ("score", "adx", "stop", "target", "rr", "atr"))
    coil, ctrig, cstop, ctgt = (df[k].values for k in ("is_coil", "coil_trigger", "coil_stop", "coil_target"))
    liq = df["liquid"].values
    slip = SLIPPAGE_BPS / 10000.0

    trades, pos, pending = [], None, None
    for i in range(1, len(df)):
        p, entered = i - 1, False

        if pos is None:
            trend_ok = (
                liq[p] and score[p] >= BUY_THRESHOLD and adx_v[p] >= MIN_ADX and rr[p] >= MIN_RR
                and stp[p] < o[i] < tgt[p] and o[i] <= c[p] + MAX_CHASE_ATR * atr[p]
            )
            if trend_ok:
                entry = o[i] * (1 + slip)
                pos = dict(kind="trend", entry=entry, stop=stp[p], target=tgt[p], risk=entry - stp[p],
                           i0=i, high=entry, armed=False)
                pending, entered = None, True
            elif coil[p] and pending is None:
                pending = dict(trigger=ctrig[p], stop=cstop[p], target=ctgt[p], expires=i + COIL_VALID_DAYS - 1)

        if pos is None and pending is not None:
            if i > pending["expires"]:
                pending = None
            elif h[i] >= pending["trigger"]:
                fill = max(o[i], pending["trigger"]) * (1 + slip)
                if pending["stop"] < fill < pending["target"]:
                    pos = dict(kind="coil", entry=fill, stop=pending["stop"], target=pending["target"],
                               risk=fill - pending["stop"], i0=i, high=fill, armed=False)
                    entered = True
                pending = None

        if pos is None:
            continue

        exit_px = None
        if not entered and pos["kind"] == "trend" and score[i - 1] <= SELL_THRESHOLD:
            exit_px = o[i] * (1 - slip)
        elif l[i] <= pos["stop"]:
            exit_px = min(o[i], pos["stop"]) * (1 - slip)
        elif USE_FIXED_TARGET and h[i] >= pos["target"]:
            exit_px = max(o[i], pos["target"]) * (1 - slip)
        elif i - pos["i0"] >= MAX_HOLD_DAYS:
            exit_px = c[i] * (1 - slip)

        if exit_px is None:  # update the trailing stop for the next bar
            pos["high"] = max(pos["high"], h[i])
            if pos["high"] >= pos["entry"] + TRAIL_AFTER_R * pos["risk"]:
                pos["armed"] = True
            if pos["armed"] and not np.isnan(atr[i]):
                pos["stop"] = max(pos["stop"], pos["high"] - TRAIL_ATR_MULT * atr[i])
            continue

        if pos["risk"] > 0:
            trades.append((pos["kind"], ((exit_px - pos["entry"]) - 2.0 * FEE_PER_TRADE) / pos["risk"]))
        pos = None
    return trades, df


def backtest(universe_mode: str = DEFAULT_UNIVERSE):
    symbols = get_universe(universe_mode)
    print(f"Universe={universe_mode} ({len(symbols)} symbols) | MIN_RR={MIN_RR}, MIN_ADX={MIN_ADX}, "
          f"risk {BACKTEST_RISK_PCT:.0%}/trade, slippage={SLIPPAGE_BPS}bps")
    print("Technicals only (no news). Note: current index lists still carry survivorship bias.\n")
    if universe_mode == "watchlist":
        print(f"{'Symbol':<8}{'T#':>4}{'TavgR':>7}{'C#':>4}{'CavgR':>7}{'Win%':>6}{'Strat':>8}{'B&H':>8}")

    allr = {"trend": [], "coil": []}
    tested = 0
    for sym in symbols:
        try:
            raw = fetch(sym)
            if len(raw) < MIN_BARS:
                if universe_mode == "watchlist":
                    print(f"{sym:<8} skipped (<{MIN_BARS} bars)")
                continue
            trades, df = simulate(raw)
        except Exception as exc:
            if universe_mode == "watchlist":
                print(f"{sym:<8} error: {exc}")
            continue

        valid = df["score"].dropna()
        if valid.empty:
            continue
        tested += 1
        hold = df["close"].iloc[-1] / df["close"].loc[valid.index[0]] - 1
        tr = [r for k, r in trades if k == "trend"]
        cr = [r for k, r in trades if k == "coil"]
        allr["trend"] += tr
        allr["coil"] += cr

        if universe_mode == "watchlist":
            if not trades:
                print(f"{sym:<8}{0:>4}{'-':>7}{0:>4}{'-':>7}{'-':>6}{'-':>8}{hold:>8.0%}")
                continue
            arr = np.array([r for _, r in trades])
            eq = np.prod(1 + BACKTEST_RISK_PCT * arr) - 1
            f = lambda x: f"{np.mean(x):.2f}" if x else "-"
            print(f"{sym:<8}{len(tr):>4}{f(tr):>7}{len(cr):>4}{f(cr):>7}{(arr > 0).mean():>6.0%}{eq:>8.0%}{hold:>8.0%}")

    print(f"\nTested {tested} symbols with >= {MIN_BARS} bars:")
    for k, v in allr.items():
        if v:
            arr = np.array(v)
            print(f"{k.upper():<6} total: {len(v)} trades, avg {np.mean(arr):.2f}R, "
                  f"win {(arr > 0).mean():.0%}, profit factor {arr[arr > 0].sum() / abs(arr[arr < 0].sum()):.2f}"
                  if (arr < 0).any() else f"{k.upper():<6} total: {len(v)} trades, avg {np.mean(arr):.2f}R, win 100%")
    print("\nPast results don't predict future ones.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--universe", choices=["watchlist", "sp500", "nasdaq100"], default=DEFAULT_UNIVERSE)
    args = ap.parse_args()
    backtest(args.universe) if args.backtest else scan(args.universe)
