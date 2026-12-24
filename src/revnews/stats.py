"""Inference helpers."""
import numpy as np
import statsmodels.api as sm


def nw(x, lags=10):
    """Mean, Newey-West t-statistic and p-value of a daily series."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    f = sm.OLS(x, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return f.params[0], f.tvalues[0], f.pvalues[0]


def block_boot_ci(x, block=20, n=5000, seed=7):
    """95% moving-block bootstrap interval for the mean."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    c = np.concatenate([[0], np.cumsum(x)])
    sums = c[block:] - c[:-block]
    k = int(np.ceil(len(x) / block))
    draw = np.random.default_rng(seed).integers(0, len(sums), (n, k))
    return np.percentile(sums[draw].sum(1) / (k * block), [2.5, 97.5])


def summary(r):
    r = np.asarray(r, float)
    m, t, p = nw(r)
    curve = np.cumsum(r)
    return {"ann_ret": m * 252, "ann_vol": r.std() * 252 ** .5, "sharpe": m / r.std() * 252 ** .5,
            "t": t, "p": p, "max_dd": (np.maximum.accumulate(np.r_[0, curve])[1:] - curve).max()}


def mean_change(a, b):
    """Annualized change in mean daily return from sample a to later sample b, and its t-statistic."""
    (ma, ta, _), (mb, tb, _) = nw(np.asarray(a)), nw(np.asarray(b))
    return (mb - ma) * 252, (mb - ma) / np.hypot(ma / ta, mb / tb)
