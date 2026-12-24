"""Independent checks on development data: separate code path, bad prints, shuffled signals."""
import numpy as np
import pandas as pd

from . import engine as E
from .config import RAW
from .stats import nw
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


if __name__ == "__main__":
    main()
