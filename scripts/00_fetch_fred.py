"""Provenance step: download the daily series used by this study from FRED
(Federal Reserve Economic Data), keyless public CSV endpoint, and write tidy
copies to data/. Run once; the outputs are committed so the rest of the study
(and CI) reproduces fully offline.

    python scripts/00_fetch_fred.py

FRED terms: series are free to use. We take daily *close* levels; indices are
price series (ex-dividend) — see the README caveats.
"""
from __future__ import annotations
import io
import sys
import time
import urllib.request
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data"
BASE = "https://fred.stlouisfed.org/graph/fredgraph.csv?id="

# series_id -> (filename, human description)
SERIES = {
    "NASDAQCOM": ("nasdaq_composite.csv", "Nasdaq Composite Index (daily close)"),
    "SP500":     ("sp500.csv",            "S&P 500 Index (daily close, 10y on FRED)"),
    "DJIA":      ("djia.csv",             "Dow Jones Industrial Average (daily close)"),
    "VIXCLS":    ("vix.csv",              "CBOE Volatility Index VIX (daily close)"),
}
UA = "backtest-overfitting-study/1.0 (research; contact via GitHub repo)"


def fetch(series_id: str) -> pd.DataFrame:
    req = urllib.request.Request(BASE + series_id, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        raw = r.read().decode("utf-8")
    df = pd.read_csv(io.StringIO(raw))
    df.columns = ["date", "close"]
    df["date"] = pd.to_datetime(df["date"])
    df["close"] = pd.to_numeric(df["close"], errors="coerce")  # FRED marks gaps "."
    df = df.dropna().reset_index(drop=True)
    return df


def main():
    OUT.mkdir(exist_ok=True)
    manifest = []
    for sid, (fname, desc) in SERIES.items():
        for attempt in range(4):
            try:
                df = fetch(sid)
                break
            except Exception as e:  # transient network
                if attempt == 3:
                    print(f"  {sid}: FAILED ({e})", file=sys.stderr)
                    df = None
                time.sleep(2 * (attempt + 1))
        if df is None or df.empty:
            continue
        df.to_csv(OUT / fname, index=False)
        manifest.append(dict(series_id=sid, file=fname, description=desc,
                             rows=len(df), start=str(df.date.iloc[0].date()),
                             end=str(df.date.iloc[-1].date())))
        print(f"  {sid:12s} {len(df):6d} rows  "
              f"{df.date.iloc[0].date()} -> {df.date.iloc[-1].date()}  -> {fname}")
    pd.DataFrame(manifest).to_csv(OUT / "_manifest.csv", index=False)
    print(f"wrote {len(manifest)} series + _manifest.csv to {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
