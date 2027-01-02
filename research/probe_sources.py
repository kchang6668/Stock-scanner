"""Quick check of which extra data sources are reachable and how much history they have."""
import io
import json
import urllib.request
import zipfile

import pandas as pd

UA = {"User-Agent": "StockScanner research admin@example.com"}


def get(url, data=None, headers=None, timeout=60):
    req = urllib.request.Request(url, data=data, headers={**UA, **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


print("== Yahoo earnings dates (yfinance)")
try:
    import yfinance as yf
    for sym in ("AAPL", "SEZL"):
        e = yf.Ticker(sym).get_earnings_dates(limit=60)
        print(sym, None if e is None else (len(e), e.index.min(), e.index.max(), list(e.columns)))
        if e is not None:
            print(e.head(3).to_string())
except Exception as exc:
    print("failed:", repr(exc))

print("\n== FINRA short interest API")
try:
    body = json.dumps({"limit": 5, "compareFilters": [
        {"compareType": "equal", "fieldName": "symbolCode", "fieldValue": "AAPL"}]}).encode()
    raw = get("https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest", data=body,
              headers={"Content-Type": "application/json", "Accept": "application/json"})
    print(raw[:1500].decode(errors="ignore"))
except Exception as exc:
    print("failed:", repr(exc))

print("\n== FINRA daily short sale volume file")
try:
    raw = get("https://cdn.finra.org/equity/regsho/daily/CNMSshvol20241115.txt")
    print(raw[:300].decode(errors="ignore"))
except Exception as exc:
    print("failed:", repr(exc))

print("\n== SEC insider transactions data set (quarterly)")
for q in ("2017q1", "2025q3"):
    try:
        raw = get(f"https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{q}_form345.zip",
                  timeout=120)
        z = zipfile.ZipFile(io.BytesIO(raw))
        print(q, f"{len(raw) / 1e6:.1f} MB", z.namelist())
        sub = pd.read_csv(z.open("SUBMISSION.tsv"), sep="\t", dtype=str, nrows=3)
        tr = pd.read_csv(z.open("NONDERIV_TRANS.tsv"), sep="\t", dtype=str, nrows=3)
        print(" SUBMISSION cols:", list(sub.columns))
        print(" NONDERIV_TRANS cols:", list(tr.columns))
    except Exception as exc:
        print(q, "failed:", repr(exc))
