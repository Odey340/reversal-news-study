"""Candidate SEC company numbers for every index member, from names, tickers and source links."""
import glob
import json
import re

import pandas as pd

from .config import RAW
from .membership import load_intervals

FAR = pd.Timestamp("2030-01-01")
STOP = {"inc", "corp", "corporation", "co", "company", "companies", "the", "ltd", "limited", "plc", "llc", "lp",
        "nv", "sa", "group", "holdings", "holding", "incorporated", "new", "de", "class", "a", "b", "c", "and",
        "international", "intl", "trust", "com"}


def norm(s):
    s = re.sub(r"\(.*?\)|/.*$", " ", s.lower()).replace("&", " ").replace("'", "").replace(".", "")
    w = [x for x in re.split(r"[^a-z0-9]+", s) if x]
    return " ".join([x for x in w if x not in STOP] or w)


def members():
    """Index members from 2006-12 on, with every company name and ticker the spell carried."""
    m = pd.read_parquet(RAW / "jb/membership_intervals.parquet")
    m = m[(m.end.isna() | (m.end > "2006-12-01")) & (m.start <= "2025-12-31")].reset_index(drop=True)
    m["base"] = m.ticker.str.replace(r"-\d{6}$", "", regex=True).str.replace("-", ".")
    iv = load_intervals()
    s, e = iv.start_date, iv.end_date.fillna(FAR)
    names, ticks = [], []
    for r in m.itertuples():
        end = r.end if pd.notna(r.end) else FAR
        over = (e.clip(upper=end) - s.clip(lower=r.start)).dt.days > 0
        c = iv[over & ((iv.ticker == r.base) | (iv.final_ticker == r.base))]
        if c.empty:  # label is a later symbol: same exit date, nearest entry date
            c = iv[over & (e == end)]
            c = c[(c.start_date - r.start).abs().dt.days < 10] if len(c) else c
        if c.empty:
            c = iv[over & (s == r.start)]
        names.append(list(dict.fromkeys(c.company)))
        ticks.append(list(dict.fromkeys([r.base, *c.ticker])))
    m["names"], m["ticks"] = names, ticks
    return m


def candidates(m):
    cur = pd.read_csv(RAW / "cur.csv", keep_default_na=False)
    cur = dict(zip(cur.Symbol, cur.CIK))
    wd = pd.read_csv(RAW / "wd.csv", dtype=str, keep_default_na=False)
    wd = wd[wd.cik.str.fullmatch(r"\d+")]
    fr = pd.concat([pd.DataFrame(json.load(open(f))["data"])[["cik", "entityName"]]
                    for f in glob.glob(str(RAW / "frames/*"))]).drop_duplicates()
    by_name, by_tick = {}, {}
    for n, c in list(zip(fr.entityName, fr.cik)) + list(zip(wd.cLabel, wd.cik)):
        by_name.setdefault(norm(n), set()).add(int(c))
    for t, c in zip(wd.t, wd.cik):
        by_tick.setdefault(t, set()).add(int(c))
    ch = pd.read_csv(RAW / "changes.csv", keep_default_na=False)
    for t, u in zip(ch.ticker, ch.source):
        for c in re.findall(r"edgar/data/(\d+)", u):
            by_tick.setdefault(t, set()).add(int(c))
    out = []
    for r in m.itertuples():
        s = {int(cur[t]) for t in r.ticks if t in cur}
        for t in r.ticks:
            s |= by_tick.get(t, set())
        for n in r.names:
            s |= by_name.get(norm(n), set())
        out.append(sorted(s))
    return out


# Matches found by hand for members the open lists miss: label -> {CIK: word its SEC name must contain}.
ADD = {
    "ACAS-201701": {817473: "american capital"}, "ADCT-201012": {61478: "adc"}, "AVGO": {1649338: "broadcom"},
    "BCR-201712": {9892: "bard"}, "BRL-200812": {10081: "barr"}, "BXLT-201606": {1620546: "baxalta"},
    "CA-201811": {356028: "ca"}, "CCU-200807": {739708: "clear channel"}, "DELL-201310": {826083: "dell"},
    "DXC": {23082: "computer sciences"}, "ESV": {314808: "ensco"}, "FII": {1056288: "federated"},
    "FMCC": {1026214: "home loan"}, "FNMA": {310522: "national mortgage"}, "GGP-201808": {1496048: "g"},
    "HNZ-201306": {46640: "heinz"}, "HOT-201609": {316206: "starwood"}, "HPC-200811": {46989: "hercules"},
    "HSH-201408": {23666: "hillshire"}, "IAC": {891103: "iac"}, "JNY-201404": {874016: "jones"},
    "KATE-201707": {352363: "kate"}, "KSS": {885639: "kohl"}, "LIN": {884905: "praxair"},
    "NE-202102": {1169055: "noble"}, "PCL-201602": {849213: "plum creek"}, "ROH-200904": {84792: "rohm"},
    "RRD": {29669: "donnelley"}, "RSHCQ-201510": {96289: "radioshack"}, "SOV-200901": {811830: "s"},
    "TT": {1160497: "ingersoll"}, "VIAV": {912093: "viavi"}, "VMC": {103973: "vulcan"},
    "VTRS": {69499: "mylan"}, "WFT": {1170565: "weatherford"}, "WYND": {1361658: "wyndham"},
    "XL-201809": {875159: "xl"},
}
# Different companies that share a name or ticker with a member.
DROP = {
    "AAL": {1088370}, "ADT-201604": {1703056}, "AIG": {1300524}, "APTV": {1543320}, "BBBY-202305": {1130713},
    "CB": {20171}, "CB-201601": {896159}, "CEG": {1004440}, "CEG-201203": {1868275}, "CNX": {1710366},
    "DD-201708": {29915, 1666700, 1751788}, "DNB": {1799208}, "ES": {1691493}, "ETFC": {1276187}, "FLR": {37748},
    "FOX": {1308161}, "FOXA": {1308161}, "GHC": {716314}, "HWM": {1675149, 1790982}, "IGT-201504": {1619762},
    "IQV": {2058873}, "IR": {1466258}, "ITT": {1524472}, "JCI": {53669}, "JCI-201609": {833444},
    "MDLZ": {1545158}, "MFE-201102": {1783317}, "MNST": {1020416}, "MWW-201610": {865752}, "NWSA": {1308161},
    "OMX-201311": {1009881, 1328581}, "PRU": {898419, 1116578}, "S-202004": {1583708}, "SE-201702": {1703399},
    "TDY": {1018963}, "TGNA": {1579684, 1635718}, "TGT": {1586554}, "TRV": {831001}, "WM": {933136},
    "ZION": {790482},
}


def all_names(d):
    return [d["name"]] + [f["name"] for f in d.get("formerNames") or []]


def match(m, info):
    """Keep candidates whose SEC name or ticker agrees, then apply ADD and DROP."""
    out = []
    for r in m.itertuples():
        want = [set(norm(n).split()) for n in r.names]
        good = []
        for c in r.cand:
            d = info[c]
            score = max([len(set(norm(h).split()) & w) / min(len(w), len(set(norm(h).split())))
                         for h in all_names(d) for w in want if norm(h) and w] or [0])
            tick = {t.replace("-", ".") for t in d["tickers"] or []} & set(r.ticks)
            if (score >= .5 or tick) and c not in DROP.get(r.ticker, ()):
                good.append(c)
        for c, word in ADD.get(r.ticker, {}).items():
            if info.get(c) and any(word in n.lower() for n in all_names(info[c])):
                good.append(c)
        out.append(sorted(set(good)))
    return out
