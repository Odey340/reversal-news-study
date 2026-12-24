"""S&P 500 membership intervals, linked through renames to today's ticker."""
import pandas as pd
from .config import RAW


def load_intervals():
    """One row per membership spell. `final_ticker` is the symbol Yahoo files the company under;
    `priceable` is False when that symbol's history belongs to a different company."""
    full = pd.read_csv(RAW / "intv.csv", parse_dates=["start_date", "end_date"],
                       keep_default_na=False, na_values={"end_date": [""]})
    ch = pd.read_csv(RAW / "changes.csv", parse_dates=["date"], keep_default_na=False)
    rem = ch[ch.action == "remove"].drop_duplicates(["ticker", "date"]).set_index(["ticker", "date"])

    # A renames to B on d while B is already a member: B's Yahoo history before d is A's.
    ren = ch[(ch.action == "remove") & (ch.reason == "rename")]
    split = []
    for r in full.itertuples(index=False):
        hit = ren[(ren.related == r.ticker) & (ren.date > r.start_date)
                  & (r.end_date is pd.NaT or ren.date < r.end_date)]
        if len(hit):
            d = hit.date.max()
            split += [(r.ticker, r.company, r.start_date, d, True), (r.ticker, r.company, d, r.end_date, False)]
        else:
            split.append((r.ticker, r.company, r.start_date, r.end_date, False))
    full = pd.DataFrame(split, columns=["ticker", "company", "start_date", "end_date", "taken_over"])

    out = []
    for r in full.itertuples():
        tick, end, reason = r.ticker, r.end_date, "current"
        if r.taken_over:
            out.append((tick, "acquired"))
            continue
        for _ in range(10):
            if pd.isna(end):
                reason = "current"
                break
            if (tick, end) not in rem.index:
                reason = "unknown"
                break
            row = rem.loc[(tick, end)]
            reason = row.reason
            if reason != "rename":
                break
            nxt = full[(full.ticker == row.related) & (full.start_date == end)]
            tick = row.related
            if nxt.empty:
                break
            end = nxt.iloc[0].end_date
        out.append((tick, reason))
    full[["final_ticker", "exit_reason"]] = out
    full["priceable"] = ~full.exit_reason.isin(["acquired", "bankruptcy"])
    full = full[(full.end_date.isna() | (full.end_date > "2004-01-01")) & (full.start_date <= "2025-12-31")]
    return full.reset_index(drop=True)
