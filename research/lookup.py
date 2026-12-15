"""
Detailed checklist for a few symbols against the scanner's rules (latest daily close).

    python research/lookup.py            # symbols below
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import breakout_model as bm  # noqa: E402
import signal_scanner as s  # noqa: E402

SYMBOLS = ["MRNA", "SNDK", "NFLX"]

spy = s.add_indicators(s.fetch(s.COIL_MARKET_SYMBOL))
model = bm.load_model()
mkt_ok = bool(s.coil_market_ok_series(spy).iloc[-1])
m = spy.iloc[-1]
print(f"SPY {m['close']:.2f} on {spy.index[-1].date()}: 50-day {m['ema50']:.2f}, 200-day {m['ema200']:.2f} "
      f"-> breakout alerts {'ON' if mkt_ok else 'PAUSED'}\n")


def ok(b):
    return "PASS" if bool(b) else "fail"


for sym in SYMBOLS:
    raw = s.fetch(sym)
    df = s.add_indicators(raw)
    a = s.analyze(sym, df)
    last = df.iloc[-1]
    c = last["close"]
    s.add_event_data([a])
    print("=" * 78)
    print(f"{sym}  close {c:.2f} on {df.index[-1].date()}  ({len(df)} bars)")
    rets = {k: c / df["close"].iloc[-1 - n] - 1 for k, n in (("1 week", 5), ("1 month", 21), ("3 months", 63), ("6 months", 126))
            if len(df) > n}
    spy_r = {k: m["close"] / spy["close"].iloc[-1 - n] - 1 for k, n in (("1 week", 5), ("1 month", 21), ("3 months", 63), ("6 months", 126))}
    print("  returns: " + " | ".join(f"{k} {v:+.1%} (SPY {spy_r[k]:+.1%})" for k, v in rets.items()))
    hi52, lo52 = df["high"].tail(252).max(), df["low"].tail(252).min()
    print(f"  52-week range {lo52:.2f} - {hi52:.2f} ({(c / hi52 - 1):+.1%} from the high); 60-day high {last['resistance']:.2f} "
          f"({last['dist_to_res'] * 100:.1f}% below)")
    print(f"  averages: 20-day {last['ema20']:.2f} | 50-day {last['ema50']:.2f} | 100-day {last['ema100']:.2f} | 200-day {last['ema200']:.2f}"
          f"  -> price {'above' if c > last['ema50'] else 'below'} 50-day, {'above' if c > last['ema200'] else 'below'} 200-day")
    print(f"  RSI {last['rsi']:.0f} | ADX {last['adx']:.0f} | ATR {last['atr']:.2f} ({last['atr'] / c:.1%} of price) | "
          f"volume x{last['vol_ratio']:.1f} of 20-day avg | 20-day low {df['low'].tail(20).min():.2f}")
    print(f"  trend score {last['score']:.0f} (scale -4..+4; TREND buy needs >= {s.BUY_THRESHOLD}, SELL at <= {s.SELL_THRESHOLD})")

    print("  TREND buy checklist:")
    print(f"    score >= {s.BUY_THRESHOLD}: {ok(last['score'] >= s.BUY_THRESHOLD)} ({last['score']:.0f})")
    print(f"    ADX >= {s.MIN_ADX:.0f}: {ok(last['adx'] >= s.MIN_ADX)} ({last['adx']:.0f})")
    print(f"    reward:risk >= {s.MIN_RR}: {ok(last['rr'] >= s.MIN_RR)} ({last['rr']:.1f}; stop {last['stop']:.2f}, target {last['target']:.2f})")
    print(f"    liquid: {ok(last['liquid'])}" + (f" | fresh breakout volume >= x{s.BREAKOUT_MIN_VOL}: "
                                                   f"{ok(last['vol_ratio'] >= s.BREAKOUT_MIN_VOL)}" if last["broke"] else ""))
    print(f"    -> TREND signal: {'YES' if bool(s.trend_signal(df).iloc[-1]) else 'no'}")

    low_n = df["low"].rolling(s.COIL_RANGE_DAYS).min().iloc[-1]
    range_n = df["high"].rolling(s.COIL_RANGE_DAYS).max().iloc[-1] - low_n
    print("  BREAKOUT (COIL) checklist:")
    print(f"    uptrend (price > 50-day > 200-day, 200-day rising): "
          f"{ok(c > last['ema50'] and last['ema50'] > last['ema200'] and last['ema200'] > df['ema200'].iloc[-21])}")
    print(f"    within {s.PROXIMITY_PCT:.0%} of the 60-day high: {ok(last['dist_to_res'] <= s.PROXIMITY_PCT and c < last['resistance'])}")
    print(f"    volatility shrinking (ATR <= {s.ATR_CONTRACTION}x its avg): {ok(last['atr'] <= last['atr_avg20'] * s.ATR_CONTRACTION)} "
          f"({last['atr'] / last['atr_avg20']:.2f}x)")
    print(f"    volume drying up (5-day <= {s.VOL_DRYUP}x 20-day): {ok(last['vol_avg5'] <= last['vol_avg20'] * s.VOL_DRYUP)} "
          f"({last['vol_avg5'] / last['vol_avg20']:.2f}x)")
    print(f"    tight {s.COIL_RANGE_DAYS}-day range (<= {s.COIL_RANGE_ATR} ATR): {ok(range_n <= s.COIL_RANGE_ATR * last['atr'])} "
          f"({range_n / last['atr']:.1f} ATR)")
    print(f"    ADX >= {s.COIL_MIN_ADX:.0f}: {ok(last['adx'] >= s.COIL_MIN_ADX)} | RSI {s.COIL_RSI_MIN}-{s.COIL_RSI_MAX}: "
          f"{ok(s.COIL_RSI_MIN <= last['rsi'] <= s.COIL_RSI_MAX)}")
    print(f"    -> COIL setup: {'YES' if bool(last['is_coil']) else 'no'}"
          + (f" (buy-stop {last['coil_trigger']:.2f}, stop {last['coil_stop']:.2f})" if last["is_coil"] else ""))

    if model is not None:
        d = bm.add_features(df, spy)
        row = d.iloc[[-1]]
        if row[bm.FEATURES].notna().all(axis=1).iloc[0]:
            o = bm.predict(model, row).iloc[0]
            inside = bool(row["cand"].iloc[0])
            print(f"  odds: new 60-day high within {bm.BO_WINDOW} sessions {o['p_fill']:.0%}, then +2R {o['p_win']:.0%}"
                  + ("" if inside else "  (OUTSIDE the model's range: not in an uptrend within 8% of the high; rough only)"))
    e = a.get("earn") or {}
    print(f"  earnings: next {e.get('next_date') or 'not announced'}"
          + (f" (in {e['to_next']} sessions)" if e.get("to_next") is not None else "")
          + (f" | last report {e['since']} sessions ago, surprise {e['surprise']:+.0f}%" if e.get("since") is not None
             and e.get("surprise") is not None else ""))
    print(f"  days to cover: {a['dtc']:.1f}" if a.get("dtc") is not None else "  days to cover: no data")
    print("  last 10 sessions:")
    for ts, r in df.tail(10).iterrows():
        print(f"    {ts.date()}  open {r['open']:8.2f}  high {r['high']:8.2f}  low {r['low']:8.2f}  close {r['close']:8.2f}  "
              f"vol x{r['vol_ratio']:.1f}  score {r['score']:+.0f}")
    print()
