# Does short-term reversal depend on news?

When an S&P 500 stock moves sharply against its industry, does the move reverse more if the company filed no
8-K? I tested this on 2007-2020 daily data with trading costs. **The 2021-2025 holdout has not been run yet.**

- No-news reversal earned 9.3% a year before costs (t = 2.9), breaks even at 5.3 bps per trade, and loses 8.0% a year at 10 bps.
- The no-news minus news gap is 3.2% a year, but the pre-registered test does not reject zero (t = 1.57).
- The gap does not widen when the VIX is high.

Read the [two-page report](report/report.pdf), the [rules set in advance](PREREGISTRATION.md) and
[every robustness variant](results/dev_robustness.csv).

## Run it

    python -m venv .venv && .venv/Scripts/activate
    pip install -r requirements.txt && pip install -e . --no-deps
    python -m revnews.all       # download, build, test on 2007-2020, write the report
    python -m revnews.verify    # independent checks
    pytest

The first run spends several minutes on SEC downloads because of the rate limit; everything is cached after that.
`python -m revnews.study --holdout` runs the main specification on 2021-2025 and refuses to run twice.

## Where things are

| File in `src/revnews` | Job |
|---|---|
| `engine.py` | Signal, ranking, overlapping portfolios, turnover |
| `timing.py` | Which close a filing belongs to |
| `cikmap.py`, `sec.py` | Match index members to SEC filers, fetch 8-Ks |
| `membership.py`, `coverage.py` | Index history through renames; the Yahoo-only coverage check that failed |
| `build.py` | Aligned day-by-stock panels |
| `study.py`, `stats.py` | Hypothesis tests, costs, robustness |
| `verify.py` | Separate recomputation, bad-print review, shuffled signals |

## Data

Raw data is not in this repo. Index history: [fja05680/sp500](https://github.com/fja05680/sp500) (MIT). Prices:
[Johnbrick123/sp500-data](https://github.com/Johnbrick123/sp500-data), without its CRSP-derived rows, cross-checked
against Yahoo. Filings: SEC EDGAR. Factors and industries: Ken French's data library.
