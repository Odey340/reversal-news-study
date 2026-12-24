"""Run the pre-registered study.  `python -m revnews.study` uses development data only.

`--holdout` runs the main specification once on 2021-2025 and refuses to run a second time.
"""
import json
import sys

import numpy as np
import pandas as pd

from . import engine as E
from .config import (COSTS_BPS, DATA, DEV_END, DEV_START, FORMATION, HOLD_END, HOLD_START, HOLDING, MIN_NAMES,
                     MIN_PRICE, N_Q, RESULTS)
from .stats import block_boot_ci, nw, summary


def load_panel(holdout=False):
    z = np.load(DATA / f"panel_{'holdout' if holdout else 'dev'}.npz")
    p = {k: z[k] for k in z.files}
    p["days"] = pd.DatetimeIndex(p["days"])
    if not holdout:
        assert p["days"].max() <= pd.Timestamp(DEV_END), "development panel leaks holdout dates"
    a, b = (HOLD_START, HOLD_END) if holdout else (DEV_START, DEV_END)
    p["sample"] = np.asarray((p["days"] >= a) & (p["days"] <= b))
    return p


def signal(p, k=FORMATION, by_sector=True, subset=None):
    r = E.formation_return(p["px"], k)
    with np.errstate(invalid="ignore"):
        elig = p["member"] & p["known"] & np.isfinite(r) & (p["raw"] > MIN_PRICE)
    if subset is not None:
        elig &= subset
    adj = E.peer_adjust(r, elig, p["sector"] if by_sector else None)
    return adj, elig


def groups(p, k=FORMATION, lead=0):
    """News groups at close t. lead>0 also uses filings from the next `lead` days (diagnostic only)."""
    def flag(ev):
        f = E.rolling_any(ev, k)
        for j in range(1, lead + 1):
            f[:-j] |= ev[j:]
        return f
    earn, other = flag(p["earn"]), flag(p["other"])
    return {"no_news": ~(earn | other), "news": earn | other, "earnings": earn, "other_news": other & ~earn}


def run(p, k=FORMATION, hold=HOLDING, by_sector=True, n_q=N_Q, subset=None, lead=0, names=None):
    adj, elig = signal(p, k, by_sector, subset)
    rank = E.ranks(-adj, elig)
    g = groups(p, k, lead)
    start = p["sample"][:, None]
    w = {n: E.weights(rank, m, n_q, MIN_NAMES) * start for n, m in {"all": elig, **g}.items()}
    both = (np.abs(w["no_news"]).sum(1) > 0) & (np.abs(w["news"]).sum(1) > 0)
    out = {}
    for n in names or w:
        out[n] = E.backtest(w[n], p["px"], hold)
    out["gap"] = E.backtest(w["no_news"] * both[:, None], p["px"], hold)[0] - \
        E.backtest(w["news"] * both[:, None], p["px"], hold)[0]
    s = p["sample"]
    out = {n: tuple(x[s] for x in v) if isinstance(v, tuple) else v[s] for n, v in out.items()}
    return out, dict(adj=adj, elig=elig, rank=rank, groups=g, w=w, both=both)


def main_table(p, out, aux):
    rows = {}
    for n, v in out.items():
        if n == "gap":
            continue
        pnl, turn, long_pnl = v
        d = summary(pnl)
        d.update(turnover_wk=turn.mean() * 5, breakeven_bps=pnl.sum() / turn.sum() * 1e4,
                 long_ann=long_pnl.mean() * 252, short_ann=(pnl - long_pnl).mean() * 252,
                 cash_days=float((np.abs(aux["w"][n][p["sample"]]).sum(1) == 0).mean()))
        for c in COSTS_BPS:
            m, t, _ = nw(pnl - turn * c / 1e4)
            d[f"net{c}_ann"], d[f"net{c}_t"] = m * 252, t
        rows[n] = d
    return pd.DataFrame(rows).T


def factor_alpha(p, pnl):
    import statsmodels.api as sm
    f = sm.OLS(pnl, sm.add_constant(p["fac"][p["sample"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
    return dict(zip(["alpha_ann", "Mkt", "SMB", "HML", "Mom"], [f.params[0] * 252, *f.params[1:]])) | {
        "alpha_t": f.tvalues[0]}


def forward(p, hold=HOLDING):
    """Return from close t+1 to close t+1+hold, last price carried if trading stops."""
    px = pd.DataFrame(p["px"]).ffill().to_numpy()
    f = np.full(px.shape, np.nan)
    f[:-(hold + 1)] = px[hold + 1:] / px[1:-hold] - 1
    f[:-1][~np.isfinite(p["px"][1:])] = np.nan
    return f


def cross_section(p, aux):
    """Daily regressions of forward return on reversal signal, news, their product and controls."""
    r1 = E.formation_return(p["px"], 1)
    vol = pd.DataFrame(r1).rolling(60, min_periods=40).std().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        size = np.log(pd.DataFrame(p["dvol"]).rolling(21, min_periods=10).mean().to_numpy())
    fwd, news = forward(p), aux["groups"]["news"]
    coef = []
    for t in np.flatnonzero(p["sample"]):
        ok = aux["elig"][t] & np.isfinite(fwd[t]) & np.isfinite(vol[t]) & np.isfinite(size[t])
        if ok.sum() < 100:
            continue
        def z(x):
            x = np.clip(x[ok], *np.nanpercentile(x[ok], [1, 99]))
            return (x - x.mean()) / x.std()
        s, n = z(-aux["adj"][t]), news[t][ok].astype(float)
        X = np.column_stack([np.ones(ok.sum()), s, n, s * n, z(vol[t]), z(size[t])])
        coef.append(np.linalg.lstsq(X, np.clip(fwd[t][ok], *np.percentile(fwd[t][ok], [1, 99])), rcond=None)[0])
    c = np.array(coef)[:, 1:]
    return pd.DataFrame([nw(x) for x in c.T], ["signal", "news", "signal_x_news", "vol", "size"],
                        ["coef", "t", "p"]).assign(coef=lambda d: d.coef * 1e4)


def matched(p, aux):
    """5-day return gap (no-news minus news) for pairs with the closest move, same day and quintile."""
    fwd, daily, dist = forward(p), [], []
    for t in np.flatnonzero(p["sample"]):
        d = []
        for sign, side in ((1, aux["rank"][t] > 1 - 1 / N_Q), (-1, aux["rank"][t] < 1 / N_Q)):
            ok = side & np.isfinite(fwd[t])
            a, b = np.flatnonzero(ok & aux["groups"]["news"][t]), np.flatnonzero(ok & aux["groups"]["no_news"][t])
            if len(a) and len(b):
                x = np.abs(aux["adj"][t][a][:, None] - aux["adj"][t][b][None])
                j = b[x.argmin(1)]
                dist.append(x.min(1).mean())
                d.append(sign * (fwd[t][j] - fwd[t][a]).mean())
        if len(d) == 2:
            daily.append(sum(d))
    m, t, pv = nw(daily)
    return {"gap_5d_bps": m * 1e4, "t": t, "p": pv, "days": len(daily), "mean_move_mismatch": float(np.mean(dist))}


def headline(p):
    out, aux = run(p)
    gap = out["gap"]
    hi = p["vix_hi"][p["sample"]]
    import statsmodels.api as sm
    v = sm.OLS(gap, sm.add_constant(hi.astype(float))).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
    m, t, pv = nw(gap)
    s = p["sample"]
    n_leg = {g: float((aux["w"][g][s] > 0).sum(1).mean()) for g in aux["w"]}
    mv = {g: float(np.nanmean(np.abs(aux["adj"][s])[aux["w"][g][s] != 0])) for g in aux["w"]}
    head = {"H1": {"gap_ann": m * 252, "t": t, "p": pv, "ci_ann": (block_boot_ci(gap) * 252).tolist(),
                   "both_tradable": float(aux["both"][s].mean())},
            "H2": {"gap_high_vix_ann": gap[hi].mean() * 252, "gap_low_vix_ann": gap[~hi].mean() * 252,
                   "diff_t": v.tvalues[1], "diff_p": v.pvalues[1], "share_high": float(hi.mean())},
            "names_per_side": n_leg, "mean_abs_move": mv,
            "alpha": {g: factor_alpha(p, out[g][0]) for g in ("all", "no_news", "news")}}
    return out, aux, head


def robustness(p):
    dv = pd.DataFrame(p["dvol"]).rolling(21, min_periods=10).mean().to_numpy()
    med = np.nanmedian(np.where(p["member"], dv, np.nan), axis=1, keepdims=True)
    with np.errstate(invalid="ignore"):
        big, small = dv >= med, dv < med
    specs = {"main": {}, "formation_3": dict(k=3), "formation_10": dict(k=10), "hold_1": dict(hold=1),
             "hold_10": dict(hold=10), "market_adjusted": dict(by_sector=False), "deciles": dict(n_q=10),
             "large_half": dict(subset=big), "small_half": dict(subset=small), "lead_4_LOOKAHEAD": dict(lead=4)}
    days = p["days"][p["sample"]]
    rows = []
    def add(name, o, mask=None):
        mask = np.ones(len(days), bool) if mask is None else mask
        d = {"spec": name}
        for g in ("all", "no_news", "news"):
            x, tr, _ = (q[mask] for q in o[g])
            m, t, _ = nw(x)
            d |= {f"{g}_ann": m * 252, f"{g}_t": t, f"{g}_breakeven_bps": x.sum() / tr.sum() * 1e4}
        m, t, _ = nw(o["gap"][mask])
        rows.append(d | {"gap_ann": m * 252, "gap_t": t})
    for name, kw in specs.items():
        o, _ = run(p, names=("all", "no_news", "news"), **kw)
        add(name, o)
        if name == "main":
            base = o
    for a, b in ((2007, 2007), (2008, 2009), (2010, 2015), (2016, 2020)):
        add(f"{a}-{b}", base, np.asarray((days.year >= a) & (days.year <= b)))
    best = np.argsort(base["no_news"][0])[-10:]
    add("without_10_best_days", base, ~np.isin(np.arange(len(days)), best))
    return pd.DataFrame(rows).set_index("spec")


def missing_stress(p, out, aux):
    """Suppose each removed member with no price sat in the long book on exit and lost L, as a no-news loser."""
    gone = pd.read_csv(DATA / "uncovered.csv", parse_dates=["end"])
    years = p["sample"].sum() / 252
    n = (aux["w"]["no_news"][p["sample"]] > 0).sum(1).mean()
    ann = out["no_news"][0].mean() * 252
    return {"uncovered_removed_members": len(gone), "no_news_ann": ann,
            **{f"no_news_ann_if_{s}_of_them_lose_{l:.0%}": ann - s * len(gone) * l / n / years
               for s in (.1, .25) for l in (.3, .6)}}


def main():
    hold = "--holdout" in sys.argv
    tag = "holdout" if hold else "dev"
    f = RESULTS / f"{tag}_headline.json"
    if hold and f.exists():
        sys.exit("The holdout has already been run. It is run once.")
    p = load_panel(hold)
    out, aux, head = headline(p)
    tab = main_table(p, out, aux)
    if not hold:
        head["matched"] = matched(p, aux)
        head["missing_stress"] = missing_stress(p, out, aux)
        reg, rob = cross_section(p, aux), robustness(p)
        reg.to_csv(RESULTS / "dev_regression.csv")
        rob.to_csv(RESULTS / "dev_robustness.csv")
    tab.to_csv(RESULTS / f"{tag}_table.csv")
    f.write_text(json.dumps(head, indent=1, default=float))
    d = pd.DataFrame({"gap": out["gap"], **{n: v[0] for n, v in out.items() if n != "gap"},
                      **{f"turn_{n}": v[1] for n, v in out.items() if n != "gap"}}, p["days"][p["sample"]])
    d.rename_axis("date").to_csv(RESULTS / f"{tag}_daily.csv", float_format="%.8f")
    pd.set_option("display.width", 220)
    print(json.dumps(head, indent=1, default=float))
    print(tab.T.round(4).to_string())
    if not hold:
        print(reg.round(3).to_string())
        print(rob.round(3).to_string())


if __name__ == "__main__":
    main()
