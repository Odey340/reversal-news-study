"""Rebuild everything on development data. Never touches the holdout run."""
from . import build, fetch_prices, fetch_raw, report, study
from .config import DATA

fetch_raw.main()
if not (DATA / "prices.parquet").exists():
    fetch_prices.main()
build.main()
study.main()
report.main()
