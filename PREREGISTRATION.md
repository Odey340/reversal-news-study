# Pre-registration

Committed before any return, signal or portfolio result was computed.

## Question
Do 5-day stock moves with no 8-K filing reverse more than moves accompanied by one?

## Hypotheses
- **H1 (primary):** mean daily gross return of no-news reversal minus news reversal > 0.
- **H2:** that gap is larger when VIX is above its median to date.
- **H3:** no-news reversal earns a positive mean return after 10 bps per trade.

Two-sided 5% tests. H1 decides the study; H2 and H3 are secondary.

## Samples
- Development: 2005-01-01 to 2020-12-31. Holdout: 2021-01-01 to 2025-12-31, run once. 2026 is unused.
- Loaders cut data at 2020-12-31 unless `holdout=True` is passed.
- Data go/no-go: at least 85% of S&P 500 member-days priced in every development year.
  Otherwise start later or change source, deciding on coverage only.

## Main specification
- Universe: S&P 500 members on day t, unadjusted close > $5, complete 5-day history.
- Signal: minus (5-day total return, less the mean over other eligible stocks in the same
  Fama-French 12 industry). Current SIC codes.
- Quintiles over all eligible stocks; the extreme quintiles are then split by news group.
- News: an 8-K (not 8-K/A) accepted after the close of t-5 and by the close of t.
  Filings after the close belong to the next trading day.
  Subgroups: earnings (Item 2.02) and other.
- Trade: signal at close t, enter close t+1, exit close t+6. Five overlapping tranches.
- Equal weight, $1 long losers, $1 short winners. Under 10 names on a side: hold cash.
- Costs: 5, 10, 20 bps on every dollar bought or sold. Borrow fees not modeled.

## Inference
- Newey-West (10 lags); moving-block bootstrap (20-day blocks) interval.
- Cross-sectional regression of forward return on signal, news, signal x news and controls.
- Move-size-matched comparison of news and no-news.

## Robustness (development only, all reported)
Formation 3 and 10 days; holding 1 and 10 days; market-adjusted; deciles; subperiods
2005-07, 2008-09, 2010-15, 2016-20; without the 10 best days; larger/smaller half by dollar
volume (free data has no historical market cap); stress test for uncovered removed members;
forward-looking news flag (+4 trading days, diagnostic only, not tradable).

## Deviations
Any change after this commit is dated and listed here.

**2026-12-24, before any signal or portfolio return was computed**
1. *Source and start date.* Yahoo alone covered 52% of member-days in 2005 and passed 85% only from
   2019. Prices now come from the `Johnbrick123/sp500-data` December 2026 snapshot, which recovers delisted names.
   Its rows copied from CRSP are discarded because no permission to redistribute them is shown.
   What remains passes 85% from 2007, so **development is 2007-2020**.
2. *Unknown news.* A stock is eligible only if it filed at least two 8-Ks in the previous 365 days;
   otherwise its news status is unknown (failed company match, or a bank filing with the FDIC).
3. *H1 gap.* Both groups trade only on signal days when both have 10 names on each side.
   Standalone group results use each group's own rule.
4. *VIX state* on return day d uses the VIX close on d-1 against its median since 2004.
5. *Move matching.* Each news stock in an extreme quintile is paired with the no-news stock of closest
   move in the same quintile and day; the difference in 5-day forward return is averaged by day.
6. *Regression controls:* 60-day volatility and log 21-day dollar volume. Variables are winsorized
   at 1%/99% and standardized each day.
7. *Subperiods* become 2007, 2008-09, 2010-15 and 2016-20.
