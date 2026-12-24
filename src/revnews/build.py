"""Build the aligned day x stock panels used by the study."""
import io
import re
import zipfile

import numpy as np
import pandas as pd

from .cikmap import ADD, candidates, match, members
from .config import DATA, RAW, RESULTS
from .engine import rolling_any
from .sec import fetch_all
from .timing import trading_day_index


def ff12(sic):
    txt = zipfile.ZipFile(RAW / "ff12.zip")
    txt = txt.read(txt.namelist()[0]).decode()
    cur, spans = None, []
    for line in txt.splitlines():
        if h := re.match(r"\s*(\d+)\s+[A-Za-z]", line):
            cur = int(h[1])
        if s := re.match(r"\s+(\d{4})-(\d{4})", line):
            spans.append((int(s[1]), int(s[2]), cur))
    return next((g for a, b, g in spans if sic and a <= int(sic) <= b), 12)


def unsplit(p):
    """Undo Yahoo's split adjustment so the $5 filter sees the price actually quoted that day."""
    s = p.stock_splits.where((p.source == "yahoo") & (p.stock_splits > 0), 1.0)
    later = s[::-1].groupby(p.ticker[::-1]).cumprod()[::-1] / s
    return p.close * later.where(p.source == "yahoo", 1.0)


def main():
    m = members()
    m["cand"] = candidates(m)
    info = fetch_all(sorted({c for x in m.cand for c in x} | {c for v in ADD.values() for c in v}))
    m["ciks"] = match(m, info)

    cols = ["date", "ticker", "close", "adj_close", "volume", "stock_splits", "source"]
    p = pd.read_parquet(RAW / "jb/prices.parquet", columns=cols, filters=[
        ("date", ">=", pd.Timestamp("2006-06-01")), ("date", "<=", pd.Timestamp("2025-12-31")),
        ("ticker", "in", sorted(set(m.ticker)))])
    p = p.sort_values(["ticker", "date"]).reset_index(drop=True)
    p["raw"] = unsplit(p)
    crsp = p.source.str.startswith("crsp")
    days = pd.DatetimeIndex(p[p.ticker == "AAPL"].date)
    ticks = sorted(p.ticker[~crsp].unique())
    wide = lambda c, q: q.pivot(index="date", columns="ticker", values=c).reindex(index=days, columns=ticks).to_numpy()
    q = p[~crsp]
    px, raw, dvol = wide("adj_close", q), wide("raw", q), wide("dv", q.assign(dv=q.close * q.volume))
    px = np.where(px > 0, px, np.nan)

    pos = {t: i for i, t in enumerate(ticks)}
    member = np.zeros(px.shape, bool)
    ev = {k: np.zeros(px.shape, bool) for k in ("earn", "other")}
    known, sector = np.zeros(px.shape, bool), np.full(len(ticks), 12)
    stamps = []
    for r in m.itertuples():
        if r.ticker not in pos:
            continue
        j = pos[r.ticker]
        end = r.end if pd.notna(r.end) else pd.Timestamp("2030-01-01")
        member[(days >= r.start) & (days < end), j] = True
        sics = [info[c]["sic"] for c in r.ciks if info[c]["sic"]]
        if sics:
            sector[j] = ff12(sics[0])
        f = pd.concat([pd.DataFrame(info[c]["rows"]) for c in r.ciks] or [pd.DataFrame(columns=["form"])])
        f = f[f.form == "8-K"]
        if f.empty:
            continue
        f = f.drop_duplicates("accessionNumber")
        t = pd.to_datetime(f.acceptanceDateTime, utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
        stamps.append(pd.DataFrame({"t": t, "filed": pd.to_datetime(f.filingDate)}))
        k = trading_day_index(t, days)
        inside = (t >= days[0]).to_numpy() & (k < len(days))
        earn = f["items"].fillna("").str.contains(r"2\.02").to_numpy()
        ev["earn"][k[inside & earn], j] = True
        ev["other"][k[inside & ~earn], j] = True
        ts = np.sort(t.values)
        n = np.searchsorted(ts, days.values) - np.searchsorted(ts, (days - pd.Timedelta(days=365)).values)
        known[:, j] |= n >= 2

    st = pd.concat(stamps).drop_duplicates()
    late = st[st.filed > st.t.dt.normalize()].t.dt.hour + st[st.filed > st.t.dt.normalize()].t.dt.minute / 60
    print("time-zone check, earliest NY hour whose filing date rolls to the next day (EDGAR cutoff 17.5):",
          late.quantile([.001, .01, .05]).round(2).tolist())

    vix = pd.read_parquet(DATA / "prices.parquet", columns=["date", "ticker", "close"])
    vix = vix[vix.ticker == "^VIX"]
    vix = pd.Series(vix.close.values, pd.to_datetime(vix.date).dt.tz_localize(None))
    hi = (vix > vix.expanding().median()).shift(1).reindex(days).fillna(False).to_numpy(bool)

    def factor(name):
        z = zipfile.ZipFile(RAW / name)
        lines = z.read(z.namelist()[0]).decode("latin1").splitlines()
        head = next(l for l in lines if l.startswith(","))
        body = [l for l in lines if re.match(r"\s*\d{8}\s*,", l)]
        d = pd.read_csv(io.StringIO("\n".join([head, *body])), index_col=0, skipinitialspace=True)
        d.index = pd.to_datetime(d.index.astype(str))
        return d / 100
    fac = factor("ff3.zip").join(factor("mom.zip"))[["Mkt-RF", "SMB", "HML", "Mom"]].reindex(days).to_numpy()

    cov = pd.DataFrame({"member": member.sum(1), "news_known": (member & known & np.isfinite(px)).sum(1)}, days)
    full = pd.read_parquet(RAW / "jb/membership_intervals.parquet")
    cov["index_size"] = [((full.start <= d) & (full.end.isna() | (full.end > d))).sum() for d in days]
    cov["priced"] = (member & np.isfinite(px)).sum(1)
    y = cov.groupby(cov.index.year).sum()
    y = pd.DataFrame({"priced": y.priced / y.index_size, "priced_and_news_known": y.news_known / y.index_size})
    y.loc[2007:].round(4).to_csv(RESULTS / "coverage.csv")
    print(y.round(3).to_string())

    # removed members that have no usable price: input to the missing-stock stress test
    gone = m[(m.end <= "2020-12-31") & (m.end >= "2007-01-01") & ~m.ticker.isin(ticks)]
    gone[["ticker", "end"]].to_csv(DATA / "uncovered.csv", index=False)

    every = dict(px=px, raw=raw, dvol=dvol, member=member, known=known, earn=ev["earn"], other=ev["other"],
                 vix_hi=hi, fac=fac)
    for name, a, b in (("dev", "2006-06-01", "2020-12-31"), ("holdout", "2020-06-01", "2025-12-31")):
        s = (days >= a) & (days <= b)
        np.savez_compressed(DATA / f"panel_{name}.npz", days=days[s].values, ticks=np.array(ticks), sector=sector,
                            **{k: v[s] for k, v in every.items()})


if __name__ == "__main__":
    main()
