"""8-K records from the open data.sec.gov submissions endpoint, cached per company."""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

from .config import RAW

UA = {"User-Agent": "reversal-news-study research script", "Accept-Encoding": "gzip, deflate"}
BASE = "https://data.sec.gov/submissions/"
CACHE = RAW / "sec"
_lock, _next = threading.Lock(), [0.0]


def _get(name):
    """Fetch one JSON file; all threads together stay under 8 requests per second."""
    f = CACHE / name
    if f.exists():
        return json.loads(f.read_text(encoding="utf8"))
    for attempt in range(4):
        with _lock:
            wait = max(0.0, _next[0] - time.monotonic())
            _next[0] = max(_next[0], time.monotonic()) + 0.125
        time.sleep(wait)
        r = requests.get(BASE + name, headers=UA, timeout=30)
        if r.status_code == 404:
            return None
        if r.ok:
            d = r.json()
            f.write_text(json.dumps(slim(d)), encoding="utf8")
            return slim(d)
        time.sleep(5 * (attempt + 1))
    r.raise_for_status()


def slim(d):
    """Keep company identity and 8-K rows only."""
    rec = d["filings"]["recent"] if "filings" in d else d
    keep = [i for i, f in enumerate(rec["form"]) if f in ("8-K", "8-K/A")]
    rows = {k: [rec[k][i] for i in keep]
            for k in ("form", "acceptanceDateTime", "filingDate", "reportDate", "items", "accessionNumber")}
    out = {"rows": rows}
    if "filings" in d:
        out.update({k: d.get(k) for k in ("cik", "name", "sic", "tickers", "formerNames")})
        out["files"] = [x["name"] for x in d["filings"]["files"]]
    return out


def company(cik):
    d = _get(f"CIK{int(cik):010d}.json")
    if d:
        for n in d["files"]:
            more = _get(n)
            for k in d["rows"]:
                d["rows"][k] = d["rows"][k] + more["rows"][k]
    return d


def fetch_all(ciks):
    CACHE.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as ex:
        return dict(zip(ciks, ex.map(company, ciks)))
