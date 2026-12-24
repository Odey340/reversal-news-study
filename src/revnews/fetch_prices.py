"""Download split-adjusted daily prices with adjusted close and split events from Yahoo, cached."""
import sys
import pandas as pd
import yfinance as yf
from .config import DATA, WARMUP
from .membership import load_intervals


def main():
    iv = load_intervals()
    ticks = sorted({t.replace(".", "-") for t in iv[iv.priceable].final_ticker}) + ["^VIX"]
    parts = []
    for i in range(0, len(ticks), 100):
        d = yf.download(ticks[i:i + 100], start=WARMUP, end="2026-01-01", auto_adjust=False, actions=True,
                        group_by="ticker", threads=16, progress=False)
        d = d.stack(level=0, future_stack=True).dropna(subset=["Close"])
        d.index.names = ["date", "ticker"]
        parts.append(d.reset_index())
    p = pd.concat(parts)
    p.columns = [c.lower().replace(" ", "_") for c in p.columns]
    p.to_parquet(DATA / "prices.parquet")
    print(len(ticks), "requested;", p.ticker.nunique(), "returned", len(p), "rows")


if __name__ == "__main__":
    sys.exit(main())
