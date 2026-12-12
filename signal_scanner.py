"""
Signal scanner: EMA 20/50/100/200 + ADX + RSI + volume + news, with a minimum
reward:risk filter and a pre-breakout coil detector. It does NOT place trades. 
It sends setups to your iPhone as push notifications via ntfy, and you place 
the order yourself in Wealthsimple. Works with US and Canadian tickers (use 
the .TO suffix for TSX, e.g. SHOP.TO).

Setup:
    pip install yfinance pandas numpy vaderSentiment
    Install the free "ntfy" app on your iPhone and subscribe to a topic name
    that only you know, then:  export NTFY_TOPIC="your-secret-topic-name"

Usage (run after the market closes; signals assume you act at the next open):
    python signal_scanner.py             # scan and push alerts
    python signal_scanner.py --backtest  # test the technical + R:R rules
"""
import argparse
import os
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

# ----------------------------- CONFIG ---------------------------------
WATCHLIST = ["AAPL", "MSFT", "NVDA", "AVGO", "MRNA", "CBRS", "SNDK", "MU", "AMD", "INTC", "TSLA", "NFLX", "HOOD", "SEZL"]
HOLDINGS = []                  # tickers you own now -> you get SELL alerts for these
BUY_THRESHOLD = 3              # total score >= this -> candidate
SELL_THRESHOLD = -2            # total score <= this on a holding -> sell alert
NEWS_HOURS = 48

# Market regime & trend-strength filters
MARKET_SYMBOL = "QQQ"          # set to None to disable broad-market filter
REQUIRE_MARKET_UPTREND = False # True = require MARKET_SYMBOL > 200 EMA for BUY signals
ADX_PERIOD = 14
MIN_ADX = 20.0                 # require ADX >= this for BUY signals (filters out flat chop)

# Pre-breakout "coil" watch parameters
PROXIMITY_PCT = 0.03           # within 3% of 60-day resistance
ATR_CONTRACTION = 0.85         # current 14-day ATR is <= 85% of its 20-day average (tightening range)

MIN_RR = 2.0                   # skip setups below this
ATR_PERIOD = 14
ATR_STOP_MULT = 1.5            # stop = close - 1.5 x ATR
RESISTANCE_DAYS = 60           # target = prior 60-day high...
BREAKOUT_ATR_MULT = 4.0        # ...or close + 4 x ATR if already above it

# Account & sizing (assumed in CAD for Wealthsimple; US tickers converted via USDCAD=X)
ACCOUNT_CURRENCY = "CAD"
RISK_PER_TRADE = 50.0          # max loss in ACCOUNT_CURRENCY if stop hits
MAX_POSITION = 2500.0          # max position value in ACCOUNT_CURRENCY
BACKTEST_RISK_PCT = 0.01
SLIPPAGE_BPS = 5.0             # 5 bps = 0.05% estimated execution slippage per side
FEE_PER_TRADE = 0.0            # set if modeling fees in backtest
SEND_EMPTY = True              # also notify when there are no setups
# -----------------------------------------------------------------------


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

    up_move = high - prev_h
    down_move = prev_l - low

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
    for n in (20, 50, 100, 200):
        df[f"ema{n}"] = df["close"].ewm(span=n, adjust=False).mean()
    df["rsi"] = rsi(df["close"])
    df["adx"] = adx(df, ADX_PERIOD)
    df["vol_avg20"] = df["volume"].rolling(20).mean()
    df["vol_ratio"] = df["volume"] / df["vol_avg20"]

    prev_c = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev_c).abs(), (df["low"] - prev_c).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / ATR_PERIOD, adjust=False).mean()
    df["atr_avg20"] = df["atr"].rolling(20).mean()

    resistance = df["high"].rolling(RESISTANCE_DAYS).max().shift(1)
    df["resistance"] = resistance
    df["dist_to_res"] = (resistance - df["close"]) / resistance
    
    # Pre-breakout coil: close is below resistance (within PROXIMITY_PCT), above 50 EMA, and ATR is tightening
    df["is_coil"] = (
        (df["close"] < resistance)
        & (df["dist_to_res"] <= PROXIMITY_PCT)
        & (df["close"] > df["ema50"])
        & (df["atr"] <= df["atr_avg20"] * ATR_CONTRACTION)
    )

    df["stop"] = df["close"] - ATR_STOP_MULT * df["atr"]
    df["target"] = np.where(df["close"] >= resistance, df["close"] + BREAKOUT_ATR_MULT * df["atr"], resistance)
    df["rr"] = (df["target"] - df["close"]) / (df["close"] - df["stop"]).replace(0, np.nan)
    return df


def technical_score(df: pd.DataFrame) -> pd.Series:
    """-4 (very bearish) to +4 (very bullish)."""
    c = df["close"]
    bull = (c > df["ema20"]) & (df["ema20"] > df["ema50"]) & (df["ema50"] > df["ema100"]) & (df["ema100"] > df["ema200"])
    bear = (c < df["ema20"]) & (df["ema20"] < df["ema50"]) & (df["ema50"] < df["ema100"]) & (df["ema100"] < df["ema200"])
    trend = np.select([bull, bear, c > df["ema200"]], [2, -2, 1], default=-1)

    # Reward pullback buying in uptrends or oversold bounces; penalize overextended RSI > 75
    pullback_buy = (c > df["ema200"]) & (df["rsi"].between(40, 55))
    rsi_s = np.select(
        [df["rsi"] > 75, df["rsi"] < 30, pullback_buy],
        [-1, 1, 1],
        default=0,
    )

    spike = df["vol_ratio"] > 1.5
    vol_s = np.where(spike, np.where(c > c.shift(1), 1, -1), 0)
    score = pd.Series(trend + rsi_s + vol_s, index=df.index)
    return score.where(df["ema200"].notna() & df["rsi"].notna() & df["vol_avg20"].notna() & df["adx"].notna())


def rr_tier(rr: float) -> str:
    return "4R+" if rr >= 4 else "3R+" if rr >= 3 else "2R+"


# --------------------------- DATA / NEWS ------------------------------
def fetch(symbol: str) -> pd.DataFrame:
    import yfinance as yf

    df = yf.Ticker(symbol).history(period="3y", interval="1d", auto_adjust=True)
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna()
    return df


def get_fx_to_account(symbol: str) -> float:
    """Returns multiplier to convert `symbol` price into ACCOUNT_CURRENCY (default CAD)."""
    is_tsx = symbol.upper().endswith(".TO")
    if ACCOUNT_CURRENCY.upper() == "CAD":
        if is_tsx:
            return 1.0
        try:
            fx = fetch("USDCAD=X")
            if not fx.empty and fx["close"].iloc[-1] > 0:
                return float(fx["close"].iloc[-1])
        except Exception:
            pass
        return 1.38  # fallback estimate if FX lookup fails
    return 1.0


def is_market_uptrend() -> bool:
    if not MARKET_SYMBOL or not REQUIRE_MARKET_UPTREND:
        return True
    try:
        mdf = add_indicators(fetch(MARKET_SYMBOL))
        last = mdf.iloc[-1]
        return bool(last["close"] > last["ema200"])
    except Exception as exc:
        print(f"  market regime check failed ({MARKET_SYMBOL}): {exc}")
        return True


def news_score(symbol: str) -> tuple[float, int]:
    """Average VADER sentiment of headlines from the last NEWS_HOURS -> (-1/0/+1, count)."""
    try:
        import yfinance as yf
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

        cutoff = datetime.now(timezone.utc) - timedelta(hours=NEWS_HOURS)
        analyzer, scores = SentimentIntensityAnalyzer(), []
        for item in yf.Ticker(symbol).news or []:
            c = item.get("content", item)
            when = c.get("pubDate") or item.get("providerPublishTime")
            if when is not None:
                ts = (
                    pd.to_datetime(when, unit="s", utc=True)
                    if isinstance(when, (int, float))
                    else pd.to_datetime(when, utc=True)
                )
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
    df = add_indicators(raw)
    tech = technical_score(df).iloc[-1]
    if pd.isna(tech):
        return None
    last = df.iloc[-1]
    total = tech + news
    fx = get_fx_to_account(symbol)

    risk_ps_local = last["close"] - last["stop"]
    risk_ps_acct = risk_ps_local * fx
    pos_val_acct = last["close"] * fx

    if risk_ps_acct > 0 and pos_val_acct > 0:
        shares = int(min(RISK_PER_TRADE / risk_ps_acct, MAX_POSITION / pos_val_acct))
    else:
        shares = 0

    return dict(
        symbol=symbol,
        close=last["close"],
        rsi=last["rsi"],
        adx=last["adx"],
        vol_ratio=last["vol_ratio"],
        tech=tech,
        news=news,
        total=total,
        stop=last["stop"],
        target=last["target"],
        rr=last["rr"],
        shares=shares,
        is_coil=bool(last["is_coil"]),
        resistance=last["resistance"],
        dist_to_res=last["dist_to_res"],
    )


def format_buy(a: dict) -> str:
    return (
        f"BUY {a['symbol']} ~{a['close']:.2f} | stop {a['stop']:.2f} | target {a['target']:.2f} | "
        f"R:R {a['rr']:.1f} ({rr_tier(a['rr'])}) | ~{a['shares']} sh | score {a['total']:.0f} "
        f"(ADX {a['adx']:.0f}, RSI {a['rsi']:.0f}, vol x{a['vol_ratio']:.1f})"
    )


def format_coil(a: dict) -> str:
    pct = a["dist_to_res"] * 100
    return (
        f"WATCH (Coil) {a['symbol']} ~{a['close']:.2f} | {pct:.1f}% below {a['resistance']:.2f} res | "
        f"score {a['total']:.0f} (ADX {a['adx']:.0f}, RSI {a['rsi']:.0f})"
    )


def notify(title: str, body: str, high: bool = False):
    topic = os.getenv("NTFY_TOPIC")
    if not topic:
        print("(NTFY_TOPIC not set, skipping push)")
        return
    req = urllib.request.Request(
        f"https://ntfy.sh/{topic}",
        data=body.encode("utf-8"),
        headers={"Title": title, "Priority": "high" if high else "default"},
    )
    urllib.request.urlopen(req, timeout=15)


def scan():
    buys, sells, coils, notes = [], [], [], []
    mkt_ok = is_market_uptrend()
    if MARKET_SYMBOL and REQUIRE_MARKET_UPTREND and not mkt_ok:
        notes.append(f"Market filter: {MARKET_SYMBOL} below 200 EMA (BUY signals suppressed)")

    for sym in dict.fromkeys(WATCHLIST + HOLDINGS):
        try:
            raw = fetch(sym)
            news, n = news_score(sym)
            a = analyze(sym, raw, news)
        except Exception as exc:
            notes.append(f"{sym}: data error ({exc})")
            continue
        if a is None:
            notes.append(f"{sym}: not enough history")
            continue

        coil_tag = " [COIL]" if a["is_coil"] else ""
        print(
            f"{sym:<8}{a['close']:>9.2f} ADX {a['adx']:>2.0f} RSI {a['rsi']:>3.0f} "
            f"tech {a['tech']:>2.0f} news {a['news']:>2.0f} total {a['total']:>2.0f} "
            f"R:R {a['rr']:.1f} ({n} headlines){coil_tag}"
        )

        if sym in HOLDINGS and a["total"] <= SELL_THRESHOLD:
            sells.append(f"SELL {sym} ~{a['close']:.2f} | score {a['total']:.0f}")
        elif sym not in HOLDINGS and a["total"] >= BUY_THRESHOLD:
            if not mkt_ok:
                notes.append(f"{sym}: score {a['total']:.0f} skipped ({MARKET_SYMBOL} below 200 EMA)")
            elif a["adx"] < MIN_ADX:
                notes.append(f"{sym}: score {a['total']:.0f} skipped (ADX {a['adx']:.1f} < {MIN_ADX})")
            elif a["rr"] >= MIN_RR and a["shares"] >= 1:
                buys.append(a)
            else:
                notes.append(f"{sym}: score {a['total']:.0f} skipped (R:R {a['rr']:.1f} < {MIN_RR} or 0 sh)")
        
        # Check for pre-breakout coil if it wasn't already triggered as a full BUY
        if sym not in HOLDINGS and a["is_coil"] and a not in buys:
            coils.append(format_coil(a))

    lines = [format_buy(a) for a in sorted(buys, key=lambda x: -x["rr"])] + sells + coils
    if lines:
        body = "\n".join(lines) + "\n\nPlace at the next open in Wealthsimple. Set your stop. Alerts only, not advice."
        print("\n" + body)
        notify(f"{len(buys) + len(sells)} setup(s), {len(coils)} watch", body, high=any(a["rr"] >= 3 for a in buys) or bool(sells))
    else:
        body = "No setups or coils meet the rules today." + ("\n" + "\n".join(notes) if notes else "")
        print("\n" + body)
        if SEND_EMPTY:
            notify("No setups today", body)


# ---------------------------- BACKTEST --------------------------------
def simulate(raw: pd.DataFrame):
    """Signals use yesterday's close, entry is today's open. Exits: stop, target, or
    score <= SELL_THRESHOLD. If stop and target fall in one bar, the stop hits first."""
    df = add_indicators(raw)
    df["score"] = technical_score(df)
    o, h, l = df["open"].values, df["high"].values, df["low"].values
    score, adx_vals, stp, tgt, rr = (
        df["score"].values,
        df["adx"].values,
        df["stop"].values,
        df["target"].values,
        df["rr"].values,
    )
    slip = SLIPPAGE_BPS / 10000.0

    r_multiples, pos = [], None
    for i in range(1, len(df)):
        entered = False
        if pos is None:
            p = i - 1
            if (
                (score[p] >= BUY_THRESHOLD)
                and (adx_vals[p] >= MIN_ADX)
                and (rr[p] >= MIN_RR)
                and (stp[p] < o[i] < tgt[p])
            ):
                entry_px = o[i] * (1.0 + slip)
                pos = {"entry": entry_px, "stop": stp[p], "target": tgt[p]}
                entered = True
        if pos is None:
            continue

        exit_px = None
        if not entered and score[i - 1] <= SELL_THRESHOLD:
            exit_px = o[i] * (1.0 - slip)
        elif l[i] <= pos["stop"]:
            exit_px = min(o[i], pos["stop"]) * (1.0 - slip)
        elif h[i] >= pos["target"]:
            exit_px = max(o[i], pos["target"]) * (1.0 - slip)

        if exit_px is not None:
            risk_amt = pos["entry"] - pos["stop"]
            if risk_amt > 0:
                net_pnl = (exit_px - pos["entry"]) - (2.0 * FEE_PER_TRADE)
                r_multiples.append(net_pnl / risk_amt)
            pos = None
    return r_multiples, df


def backtest():
    print(
        f"MIN_RR={MIN_RR}, MIN_ADX={MIN_ADX}, risk {BACKTEST_RISK_PCT:.0%}/trade, "
        f"slippage={SLIPPAGE_BPS}bps"
    )
    print(f"{'Symbol':<9}{'Trades':>7}{'Win%':>6}{'AvgR':>6}{'Strategy':>10}{'Buy&Hold':>10}")
    for sym in WATCHLIST:
        try:
            r, df = simulate(fetch(sym))
        except Exception as exc:
            print(f"{sym:<9} error: {exc}")
            continue
        valid = df["score"].dropna()
        hold = df["close"].iloc[-1] / df["close"].loc[valid.index[0]] - 1 if len(valid) else float("nan")
        if not r:
            print(f"{sym:<9}{0:>7}{'-':>6}{'-':>6}{'-':>10}{hold:>10.1%}")
            continue
        arr = np.array(r)
        eq = np.prod(1 + BACKTEST_RISK_PCT * arr) - 1
        print(f"{sym:<9}{len(arr):>7}{(arr > 0).mean():>6.0%}{arr.mean():>6.2f}{eq:>10.1%}{hold:>10.1%}")
    print("\nFew trades means weak statistics. Past results don't predict future ones.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backtest", action="store_true")
    args = ap.parse_args()
    backtest() if args.backtest else scan()
