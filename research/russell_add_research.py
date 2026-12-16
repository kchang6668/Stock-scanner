"""
Do Russell index ADDITIONS pick winners? (the outside event behind BYND's December 2026 run)

FTSE Russell publishes preliminary lists of stocks joining the Russell 3000 and the Russell
Microcap every Friday after the close for ~5 weeks before each reconstitution, then the change
takes effect after the close on recon day. Index funds must buy the added stocks by then.

This script downloads every list it can find (2023 onward), takes each stock's FIRST appearance
as the announcement, and measures, against the Russell 2000 ETF (IWM) over the same days:
  PRE   : buy the next open after the first list, sell at the recon-day close
  POST  : recon-day close to 5 and 20 sessions later (the usual "sell the news" fade)
  ODDS  : did it rise +10% / +30% within 20 sessions of the entry, versus the SAME stock's
          own 20-session windows in the year before (each stock is its own control)
  SCAN  : TREND / COIL trades from signal_scanner.simulate() on added stocks, split by
          whether they were entered during the announce-to-recon window or not.

Run on GitHub Actions (workflow input "research"):  python research/russell_add_research.py
"""
import io
import re
import sys
import time
import urllib.request
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import signal_scanner as ss  # noqa: E402

BASE = "https://www.lseg.com/content/dam/ftse-russell/en_us/documents/other/"
INDEXES = {"ru3000": "Russell 3000", "rmicro": "Russell Microcap"}
VARIANTS = ("{i}-additions-{d}.pdf", "{i}-additions-preliminary-{d}.pdf", "{i}-additions-final-{d}.pdf")
# Fridays to try: annual June recon up to 2025, then June + December (semi-annual from 2026)
WINDOWS = [(date(y, 5, 8), date(y, 6, 30)) for y in (2023, 2024, 2025, 2026)] + [(date(2026, 11, 1), date(2026, 12, 20))]
INDUSTRIES = ("Technology|Health Care|Financials|Real Estate|Industrials|Consumer Discretionary|"
              "Consumer Staples|Energy|Utilities|Basic Materials|Telecommunications")
LINE = re.compile(rf"^(.+?)\s+([A-Z][A-Z0-9.]{{0,6}})\s+({INDUSTRIES})\s*$")
BENCH = "IWM"
FWD = 20


def fridays(a: date, b: date):
    d = a + timedelta(days=(4 - a.weekday()) % 7)
    while d <= b:
        yield d
        d += timedelta(days=7)


def get(url: str) -> bytes | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            data = r.read()
        return data if data[:4] == b"%PDF" else None
    except Exception:
        return None


def parse(pdf: bytes) -> list[str]:
    from pypdf import PdfReader
    syms = []
    for page in PdfReader(io.BytesIO(pdf)).pages:
        for ln in (page.extract_text() or "").splitlines():
            m = LINE.match(ln.strip())
            if m and m.group(2) not in ("Symbol",):
                syms.append(m.group(2).replace(".", "-"))
    return syms


def collect() -> pd.DataFrame:
    """One row per (stock, index, recon): first list date (announce) and recon date (last list)."""
    rows = []
    for a, b in WINDOWS:
        for idx in INDEXES:
            lists = {}
            for fri in fridays(a, b):
                d = fri.strftime("%Y%m%d")
                for v in VARIANTS:
                    pdf = get(BASE + v.format(i=idx, d=d))
                    if pdf:
                        try:
                            lists[fri] = set(parse(pdf))
                        except Exception as exc:
                            print(f"  parse failed {idx} {d}: {exc}")
                        break
                time.sleep(0.2)
            if not lists:
                print(f"  no {idx} lists found {a}..{b}")
                continue
            recon = max(lists)
            print(f"  {idx} {a.year}{'-Dec' if a.month > 6 else ''}: {len(lists)} lists, "
                  f"{sorted(lists)[0]} .. {recon}, {len(set().union(*lists.values()))} names")
            first = {}
            for fri in sorted(lists):
                for s in lists[fri]:
                    first.setdefault(s, fri)
            for s, f in first.items():
                rows.append(dict(symbol=s, index=idx, announce=pd.Timestamp(f), recon=pd.Timestamp(recon),
                                 on_final=s in lists[recon]))
    return pd.DataFrame(rows)


def pos_after(df: pd.DataFrame, t: pd.Timestamp) -> int | None:
    i = df.index.searchsorted(t, side="right")
    return int(i) if i < len(df) else None


def pos_at(df: pd.DataFrame, t: pd.Timestamp) -> int | None:
    i = df.index.searchsorted(t, side="right") - 1
    return int(i) if i >= 0 else None


def window_ret(df, i0, i1, use_open=False):
    if i0 is None or i1 is None or i1 >= len(df) or i1 < i0:
        return np.nan
    start = df["open"].iloc[i0] if use_open else df["close"].iloc[i0]
    return df["close"].iloc[i1] / start - 1


def hits(df, i0, n=FWD):
    """max high within n sessions after entering at the open of i0, relative to that open."""
    if i0 is None or i0 + n > len(df):
        return np.nan, np.nan, np.nan
    e = df["open"].iloc[i0]
    hi = df["high"].iloc[i0:i0 + n].max() / e - 1
    lo = df["low"].iloc[i0:i0 + n].min() / e - 1
    return hi, lo, df["close"].iloc[i0 + n - 1] / e - 1


def control(df, i_announce):
    """The same stock's own 20-session windows in the year before the announcement."""
    out = []
    for i in range(max(i_announce - 260, 1), i_announce - FWD - 5, 5):
        out.append(hits(df, i))
    return np.array(out) if out else np.empty((0, 3))


def fmt(x, pct=True):
    return "   -   " if x is None or not np.isfinite(x) else (f"{x * 100:+6.1f}%" if pct else f"{x:6.1f}")


def main():
    print("Collecting Russell additions lists ...")
    ev = collect()
    if ev.empty:
        print("No lists found; the URL pattern may have changed.")
        return
    syms = sorted(set(ev["symbol"]))
    print(f"{len(ev)} additions, {len(syms)} stocks. Downloading prices ...")
    data = ss.load_data(syms + [BENCH], period="5y")
    iwm = data.get(BENCH)

    recs, scan_trades = [], []
    for r in ev.itertuples():
        df = data.get(r.symbol)
        if df is None or len(df) < 60:
            continue
        ia, ir = pos_after(df, r.announce), pos_at(df, r.recon)   # entry = first open after the list
        if ia is None or ir is None or ir < ia:
            continue
        ba, br = pos_after(iwm, r.announce), pos_at(iwm, r.recon)
        pre = window_ret(df, ia, ir, use_open=True)
        pre_b = window_ret(iwm, ba, br, use_open=True)
        post5 = window_ret(df, ir, ir + 5)
        post20 = window_ret(df, ir, ir + 20)
        b5 = window_ret(iwm, br, br + 5)
        b20 = window_ret(iwm, br, br + 20)
        hi, lo, r20 = hits(df, ia)
        ctl = control(df, ia)
        price = df["open"].iloc[ia]
        dv = (df["close"] * df["volume"]).iloc[max(ia - 20, 0):ia].mean()
        run_before = df["close"].iloc[ia - 1] / df["close"].iloc[max(ia - 21, 0)] - 1
        recs.append(dict(
            symbol=r.symbol, index=r.index, year=r.recon.year, price=price, dvol=dv, run_before=run_before,
            on_final=r.on_final, pre=pre, pre_x=pre - pre_b, post5_x=post5 - b5, post20_x=post20 - b20,
            hit10=hi >= 0.10 if np.isfinite(hi) else np.nan, hit30=hi >= 0.30 if np.isfinite(hi) else np.nan,
            dd30=lo <= -0.30 if np.isfinite(lo) else np.nan, r20=r20,
            c_hit10=np.mean(ctl[:, 0] >= 0.10) if len(ctl) else np.nan,
            c_hit30=np.mean(ctl[:, 0] >= 0.30) if len(ctl) else np.nan,
            c_r20=np.nanmedian(ctl[:, 2]) if len(ctl) else np.nan,
        ))
        # do the scanner's own setups do better inside the announce -> recon window?
        if len(df) >= ss.MIN_BARS:
            try:
                for t in ss.simulate(ss.add_indicators(df)):
                    inside = df.index[ia] <= t["entry_date"] <= df.index[ir]
                    near = abs((t["entry_date"] - df.index[ia]).days) <= 400
                    if near:
                        scan_trades.append(dict(kind=t["kind"], r=t["r"], inside=inside))
            except Exception:
                pass

    R = pd.DataFrame(recs)
    if R.empty:
        print("No usable price data.")
        return
    R.to_csv(Path(__file__).with_name("russell_add_results.csv"), index=False)

    def block(name, g):
        if len(g) < 5:
            print(f"  {name:<28} n={len(g):<4} (too few)")
            return
        print(f"  {name:<28} n={len(g):<4} PRE vs IWM med {fmt(g.pre_x.median())} beat {g.pre_x.gt(0).mean():4.0%} | "
              f"POST5 {fmt(g.post5_x.median())} POST20 {fmt(g.post20_x.median())} | "
              f"+30% in 20d {g.hit30.mean():5.1%} (own normal {g.c_hit30.mean():5.1%}) | "
              f"+10% {g.hit10.mean():5.1%} ({g.c_hit10.mean():5.1%}) | -30% {g.dd30.mean():5.1%} | "
              f"20d med {fmt(g.r20.median())} ({fmt(g.c_r20.median())})")

    print("\nRUSSELL ADDITIONS vs the Russell 2000 ETF (medians; 'own normal' = same stock, prior year)\n")
    block("all", R)
    for k, lab in INDEXES.items():
        block(lab, R[R["index"] == k])
    print("\nBy price at entry:")
    block("under $5", R[R.price < 5])
    block("$5-10", R[(R.price >= 5) & (R.price < 10)])
    block("$10+", R[R.price >= 10])
    print("\nBy run-up in the 20 sessions BEFORE the first list:")
    block("fell or flat (<= 0%)", R[R.run_before <= 0])
    block("up 0-30%", R[(R.run_before > 0) & (R.run_before <= 0.3)])
    block("up 30%+ already", R[R.run_before > 0.3])
    print("\nBy recon:")
    for y in sorted(R.year.unique()):
        block(str(y), R[R.year == y])
    print("\nDropped before the final list (preliminary only):")
    block("not on final list", R[~R.on_final])

    T = pd.DataFrame(scan_trades)
    print("\nYOUR SCANNER'S TREND / COIL trades in these stocks (within ~a year of the add):")
    if T.empty:
        print("  none (most adds are under $10 / $50M a day, outside the scanner's filter)")
    else:
        for inside, lab in ((True, "entered announce -> recon"), (False, "entered at other times")):
            g = T[T.inside == inside]
            print(f"  {lab:<26}: {ss.summarize(list(g.r))}")
    print("\nRead it as: an edge needs the +30% / +10% rates clearly above 'own normal', PRE beating IWM "
          "well over half the time, and enough trades. Lists before 2023 are not online at these URLs, "
          "and stocks delisted since are missing, so treat good numbers as optimistic.")


if __name__ == "__main__":
    main()
