"""
Signal scanner: EMA 20/50/100/200 + RSI + volume + news, with a 2:1 minimum
reward:risk filter. It does NOT place trades. It sends setups to your iPhone
as push notifications, and you place the order yourself in Wealthsimple or
Questrade. Works with US and Canadian tickers (use the .TO suffix for TSX,
e.g. SHOP.TO).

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

MIN_RR = 2.0                   # skip setups below this
ATR_PERIOD = 14
ATR_STOP_MULT = 1.5            # stop = close - 1.5 x ATR
RESISTANCE_DAYS = 60           # target = prior 60-day high...
BREAKOUT_ATR_MULT = 4.0        # ...or close + 4 x ATR if already above it

RISK_PER_TRADE = 50            # money you'd lose if the stop hits (account currency)
MAX_POSITION = 2500            # cap on position size
BACKTEST_RISK_PCT = 0.01
SEND_EMPTY = True              # also notify when there are no setups
# -----------------------------------------------------------------------


# ------------------------- INDICATORS --------------------------------
def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain, loss = delta.clip(lower=0), -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    return 100 - 100 / (1 + avg_gain / avg_loss.replace(0, np.nan))


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for n in (20, 50, 100, 200):
        df[f"ema{n}"] = df["close"].ewm(span=n, adjust=False).mean()
    df["rsi"] = rsi(df["close"])
    df["vol_avg20"] = df["volume"].rolling(20).mean()
    df["vol_ratio"] = df["volume"] / df["vol_avg20"]

    prev_c = df["close"].shift(1)
    tr = pd.concat([df.high - df.low, (df.high - prev_c).abs(), (df.low - prev_c).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / ATR_PERIOD, adjust=False).mean()

    resistance = df["high"].rolling(RESISTANCE_DAYS).max().shift(1)
    df["stop"] = df["close"] - ATR_STOP_MULT * df["atr"]
    df["target"] = np.where(df["close"] >= resistance, df["close"] + BREAKOUT_ATR_MULT * df["atr"], resistance)
    df["rr"] = (df["target"] - df["close"]) / (df["close"] - df["stop"])
    return df


def technical_score(df: pd.DataFrame) -> pd.Series:
    """-4 (very bearish) to +4 (very bullish)."""
    c = df["close"]
    bull = (c > df.ema20) & (df.ema20 > df.ema50) & (df.ema50 > df.ema100) & (df.ema100 > df.ema200)
    bear = (c < df.ema20) & (df.ema20 < df.ema50) & (df.ema50 < df.ema100) & (df.ema100 < df.ema200)
    trend = np.select([bull, bear, c > df.ema200], [2, -2, 1], default=-1)
    rsi_s = np.select([df.rsi > 75, df.rsi < 30], [-1, 1], default=0)
    spike = df.vol_ratio > 1.5
    vol_s = np.where(spike, np.where(c > c.shift(1), 1, -1), 0)
    score = pd.Series(trend + rsi_s + vol_s, index=df.index)
    return score.where(df.ema200.notna() & df.rsi.notna() & df.vol_avg20.notna())


def rr_tier(rr: float) -> str:
    return "4R+" if rr >= 4 else "3R+" if rr >= 3 else "2R+"


# --------------------------- DATA / NEWS ------------------------------
def fetch(symbol: str) -> pd.DataFrame:
    import yfinance as yf

    df = yf.Ticker(symbol).history(period="3y", interval="1d", auto_adjust=True)
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna()
    return df


def news_score(symbol: str) -> tuple[float, int]:
    """Average VADER sentiment of headlines from the last NEWS_HOURS -> (-1/0/+1, count)."""
    try:
        import yfinance as yf
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

        cutoff = datetime.now(timezone.utc) - timedelta(hours=NEWS_HOURS)
        analyzer, scores = SentimentIntensityAnalyzer(), []
        for item in yf.Ticker(symbol).news or []:
            c = item.get("content", item)  # yfinance has used two response shapes
            when = c.get("pubDate") or item.get("providerPublishTime")
            if when is not None:
                ts = pd.to_datetime(when, unit="s", utc=True) if isinstance(when, (int, float)) \
                    else pd.to_datetime(when, utc=True)
                if ts < cutoff:
                    continue
            text = f"{c.get('title') or ''}. {c.get('summary') or ''}"
            scores.append(analyzer.polarity_scores(text)["compound"])
        if not scores:
            return 0.0, 0
        avg = sum(scores) / len(scores)
        return (1.0 if avg > 0.2 else -1.0 if avg < -0.2 else 0.0), len(scores)
    except Exception as exc:  # news is a tiebreaker; never let it break the scan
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
    risk_ps = last.close - last.stop
    shares = int(min(RISK_PER_TRADE / risk_ps, MAX_POSITION / last.close)) if risk_ps > 0 else 0
    return dict(symbol=symbol, close=last.close, rsi=last.rsi, vol_ratio=last.vol_ratio, tech=tech,
                news=news, total=total, stop=last.stop, target=last.target, rr=last.rr, shares=shares)


def format_buy(a: dict) -> str:
    return (f"BUY {a['symbol']} ~{a['close']:.2f} | stop {a['stop']:.2f} | target {a['target']:.2f} | "
            f"R:R {a['rr']:.1f} ({rr_tier(a['rr'])}) | ~{a['shares']} sh | score {a['total']:.0f} "
            f"(RSI {a['rsi']:.0f}, vol x{a['vol_ratio']:.1f})")


def notify(title: str, body: str, high: bool = False):
    topic = os.getenv("NTFY_TOPIC")
    if not topic:
        print("(NTFY_TOPIC not set, skipping push)")
        return
    req = urllib.request.Request(
        f"https://ntfy.sh/{topic}", data=body.encode("utf-8"),
        headers={"Title": title, "Priority": "high" if high else "default"},
    )
    urllib.request.urlopen(req, timeout=15)


def scan():
    buys, sells, notes = [], [], []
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
        print(f"{sym:<8}{a['close']:>9.2f} RSI {a['rsi']:>3.0f} tech {a['tech']:>2.0f} news {a['news']:>2.0f} "
              f"total {a['total']:>2.0f} R:R {a['rr']:.1f} ({n} headlines)")
        if sym in HOLDINGS and a["total"] <= SELL_THRESHOLD:
            sells.append(f"SELL {sym} ~{a['close']:.2f} | score {a['total']:.0f}")
        elif sym not in HOLDINGS and a["total"] >= BUY_THRESHOLD:
            if a["rr"] >= MIN_RR and a["shares"] >= 1:
                buys.append(a)
            else:
                notes.append(f"{sym}: score {a['total']:.0f} but R:R {a['rr']:.1f} < {MIN_RR}, skipped")

    lines = [format_buy(a) for a in sorted(buys, key=lambda x: -x["rr"])] + sells
    if lines:
        body = "\n".join(lines) + "\n\nPlace at the next open. Set your stop. Signals only, not advice."
        print("\n" + body)
        notify(f"{len(lines)} setup(s) today", body, high=any(a["rr"] >= 3 for a in buys) or bool(sells))
    else:
        body = "No setups meet the rules today." + ("\n" + "\n".join(notes) if notes else "")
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
    score, stp, tgt, rr = (df[x].values for x in ("score", "stop", "target", "rr"))

    r_multiples, pos = [], None
    for i in range(1, len(df)):
        entered = False
        if pos is None:
            p = i - 1
            if (score[p] >= BUY_THRESHOLD) and (rr[p] >= MIN_RR) and (stp[p] < o[i] < tgt[p]):
                pos = {"entry": o[i], "stop": stp[p], "target": tgt[p]}
                entered = True
        if pos is None:
            continue
        exit_px = None
        if not entered and score[i - 1] <= SELL_THRESHOLD:
            exit_px = o[i]
        elif l[i] <= pos["stop"]:
            exit_px = min(o[i], pos["stop"])
        elif h[i] >= pos["target"]:
            exit_px = max(o[i], pos["target"])
        if exit_px is not None:
            r_multiples.append((exit_px - pos["entry"]) / (pos["entry"] - pos["stop"]))
            pos = None
    return r_multiples, df


def backtest():
    print(f"MIN_RR={MIN_RR}, risk {BACKTEST_RISK_PCT:.0%} of equity per trade (no news, no fees)")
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
