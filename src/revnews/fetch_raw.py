"""Download every raw input except Yahoo prices and SEC filings (those have their own steps)."""
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor

import requests

from .config import RAW
from .sec import UA

SP = "https://raw.githubusercontent.com/fja05680/sp500/6dbde3d1160add8a45ce407d226929854229f8c9/"
JB = "https://github.com/Johnbrick123/sp500-data/releases/download/snapshot-2026-12/"
KF = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
PRICES_SHA256 = "d078a56d7b1c36ebe5119023adc65dbce778eabf29304529607d8be417e6b395"
SPARQL = ('SELECT ?c ?cLabel ?cik ?t WHERE { ?c wdt:P5531 ?cik . OPTIONAL { ?c p:P414 ?s . ?s pq:P249 ?t . } '
          'SERVICE wikibase:label { bd:serviceParam wikibase:language "en". } }')
FILES = {
    "intv.csv": SP + "S%26P%20500%20Ticker%20Intervals.csv",
    "cur.csv": SP + "S%26P%20500%20Current%20Components.csv",
    "changes.csv": SP + "inputs/sp500_changes.csv",
    "jb/prices.parquet": JB + "prices.parquet",
    "jb/membership_intervals.parquet": JB + "membership_intervals.parquet",
    "ff12.zip": KF + "Siccodes12.zip",
    "ff3.zip": KF + "F-F_Research_Data_Factors_daily_CSV.zip",
    "mom.zip": KF + "F-F_Momentum_Factor_daily_CSV.zip",
    **{f"frames/fr_CY{y}Q4I.json": f"https://data.sec.gov/api/xbrl/frames/us-gaap/Assets/USD/CY{y}Q4I.json"
       for y in (2009, 2012, 2016, 2020, 2024)},
}


def get(item):
    name, url = item
    f = RAW / name
    if f.exists():
        return f"kept {name}"
    f.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(url, headers=UA, timeout=300)
    r.raise_for_status()
    f.write_bytes(r.content)
    return f"got {name}"


def main():
    with ThreadPoolExecutor(4) as ex:
        print("\n".join(ex.map(get, FILES.items())))
    if not (RAW / "wd.csv").exists():
        r = requests.get("https://query.wikidata.org/sparql", params={"query": SPARQL},
                         headers=UA | {"Accept": "text/csv"}, timeout=120)
        r.raise_for_status()
        (RAW / "wd.csv").write_bytes(r.content)
    if hashlib.sha256((RAW / "jb/prices.parquet").read_bytes()).hexdigest() != PRICES_SHA256:
        sys.exit("prices.parquet does not match the snapshot used in this study")


if __name__ == "__main__":
    main()
