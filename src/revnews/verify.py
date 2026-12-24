"""Independent checks: separate code path, bad prints, shuffled signals. `--holdout` checks the saved holdout run."""
import sys

import numpy as np
import pandas as pd

from . import engine as E
from .config import RAW, RESULTS
from .stats import mean_change, nw
from .study import load_panel, run


def recompute_tranche(p, aux, t):
    """Rebuild one day's no-news portfolio from the raw file with plain pandas; return its 5-day P&L."""
    days, ticks = p["days"], p["ticks"]
    raw = pd.read_parquet(RAW / "jb/prices.parquet", columns=["date", "ticker", "adj_close", "source"],
                          filters=[("date", ">=", days[t - 5]), ("date", "<=", days[t + 6])])
    raw = raw[~raw.source.str.startswith("crsp")].set_index(["date", "ticker"]).adj_close.unstack()
    el = ticks[aux["elig"][t]]
    mom = raw.loc[days[t], el] / raw.loc[days[t - 5], el] - 1
    sec = pd.Series(p["sector"][aux["elig"][t]], el)
    rel = pd.Series({s: mom[s] - mom[(sec == sec[s]) & (mom.index != s)].mean() for s in el})
    order = rel.sort_values()
    n = len(order) / 5
    quiet = set(ticks[aux["groups"]["no_news"][t]])
    lo = [s for i, s in enumerate(order.index) if (i + .5) / len(order) < .2 and s in quiet]
    hi = [s for i, s in enumerate(order.index) if (i + .5) / len(order) > .8 and s in quiet]
    f = raw.ffill()
    ret = f.loc[days[t + 6]] / f.loc[days[t + 1]] - 1
    ret = ret.where(raw.loc[days[t + 1]].notna(), 0.0)  # no quote on the entry day: the order is not filled
    return ret[lo].mean() - ret[hi].mean(), len(lo), len(hi), n


def main():
    p = load_panel()
    out, aux = run(p)
    print("1. separate pandas recomputation of single tranches (5-day P&L)")
    for t in (400, 700, 1234, 2222, 3333):
        w = np.zeros_like(aux["w"]["no_news"]); w[t] = aux["w"]["no_news"][t]
        eng = E.backtest(w, p["px"])[0].sum() * 5
        ref, a, b, _ = recompute_tranche(p, aux, t)
        print(f"   {p['days'][t].date()} engine {eng:+.6f} pandas {ref:+.6f} names {a}/{b}")
        assert abs(eng - ref) < 1e-9

    r = E.formation_return(p["px"], 1)
    s = p["sample"][:, None] & p["member"]
    big = np.argwhere(s & (np.abs(np.nan_to_num(r)) > .4))
    d = pd.DataFrame([(p["days"][i].date(), p["ticks"][j], r[i, j], r[i + 1, j] if i + 1 < len(r) else np.nan)
                      for i, j in big], columns=["date", "ticker", "ret", "next_ret"])
    d["bounced_back"] = ((1 + d.ret) * (1 + d.next_ret) - 1).abs() < .05
    print(f"2. {len(d)} one-day moves over 40%; reversed next day (possible bad print): {d.bounced_back.sum()}")
    print(d.to_string(index=False))
    q = p["px"].copy()
    clip = np.where(np.isfinite(r), np.clip(r, -.4, .4), 0)
    q = np.where(np.isfinite(q), np.exp(np.cumsum(np.log1p(clip), 0)), np.nan)
    o2, _ = run(dict(p, px=q), names=("no_news", "news"))
    for n in ("no_news", "news"):
        print(f"   {n}: main {out[n][0].mean()*252:.4f}, moves capped at 40% {o2[n][0].mean()*252:.4f}")
    print(f"   gap: main t {nw(out['gap'])[1]:.2f}, capped t {nw(o2['gap'])[1]:.2f}")

    print("3. shuffled signal on real prices (t-statistics should look like noise)")
    rng, ts = np.random.default_rng(11), []
    for _ in range(20):
        rk = E.ranks(rng.random(p["px"].shape), aux["elig"])
        ts.append(nw(E.backtest(E.weights(rk, aux["groups"]["no_news"] & aux["elig"]) * p["sample"][:, None],
                                p["px"])[0][p["sample"]])[1])
    print("   ", np.round(ts, 1).tolist(), "sd", round(float(np.std(ts)), 2))


def check_holdout():
    """Added after the holdout run. Checks the saved output; no new specification is run."""
    p = load_panel(True)
    out, aux = run(p)
    d = pd.read_csv(RESULTS / "holdout_daily.csv", index_col=0, parse_dates=True)
    v = pd.read_csv(RESULTS / "dev_daily.csv", index_col=0, parse_dates=True)
    gap = max(np.abs(out["no_news"][0] - d.no_news).max(), np.abs(out["gap"] - d.gap).max())
    print(f"1. rerun against saved daily returns, largest difference {gap:.1e}")
    assert gap < 1e-7
    print("2. separate pandas recomputation of single tranches (5-day P&L)")
    for t in (160, 420, 700, 1000, 1300):
        w = np.zeros_like(aux["w"]["no_news"]); w[t] = aux["w"]["no_news"][t]
        eng = E.backtest(w, p["px"])[0].sum() * 5
        ref, a, b, _ = recompute_tranche(p, aux, t)
        print(f"   {p['days'][t].date()} engine {eng:+.6f} pandas {ref:+.6f} names {a}/{b}")
        assert abs(eng - ref) < 1e-9
    r = E.formation_return(p["px"], 1)
    print("3. one-day moves over 40%")
    for i, j in np.argwhere(p["sample"][:, None] & p["member"] & (np.abs(np.nan_to_num(r)) > .4)):
        print(f"   {p['days'][i].date()} {p['ticks'][j]:5} {r[i, j]:+.3f} next day {r[i + 1, j]:+.3f}")
    print("4. holdout minus development mean, % a year (post hoc)")
    for c in ("no_news", "news", "gap"):
        diff, t = mean_change(v[c], d[c])
        print(f"   {c}: {diff * 100:+.1f} (t {t:+.2f})")
    print("5. gross return by calendar year, % (post hoc)")
    print((d[["no_news", "news", "gap"]].groupby(d.index.year).sum() * 100).round(1).to_string())


if __name__ == "__main__":
    check_holdout() if "--holdout" in sys.argv else main()
