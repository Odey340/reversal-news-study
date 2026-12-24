"""Share of S&P 500 member-days that have a usable Yahoo price, by year. Looks at no returns."""
import pandas as pd
from .config import DATA, RESULTS
from .membership import load_intervals


def coverage_table():
    iv = load_intervals()
    px = pd.read_parquet(DATA / "prices.parquet", columns=["date", "ticker"])
    days = px[px.ticker == "^VIX"].date
    have = px.groupby("ticker").date.apply(set)
    rows = []
    for r in iv.itertuples():
        d = days[(days >= r.start_date) & (r.end_date is pd.NaT or days < r.end_date)]
        t = r.final_ticker.replace(".", "-")
        ok = d.isin(have[t]) if r.priceable and t in have.index else pd.Series(False, index=d.index)
        rows.append(pd.DataFrame({"year": d.dt.year, "ok": ok, "reason": r.exit_reason, "ticker": r.ticker}))
    return pd.concat(rows)


if __name__ == "__main__":
    c = coverage_table()
    t = c.groupby("year").ok.agg(["mean", "size"])
    t.to_csv(RESULTS / "coverage_yahoo_only.csv")
    print(t.round(3).to_string())
    print(c[~c.ok].groupby("reason").size())
    m = c[~c.ok & ~c.reason.isin(["acquired", "bankruptcy"])].groupby(["ticker", "reason"]).size()
    print(m.sort_values(ascending=False).head(60).to_string())
