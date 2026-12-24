"""Signal and portfolio engine. All arrays are (days x stocks); row t is the close of day t."""
import numpy as np


def formation_return(px, k):
    """k-day return ending at t; NaN unless every price in the window exists."""
    out = np.full(px.shape, np.nan)
    ok = np.isfinite(px)
    full = np.ones((len(px) - k, px.shape[1]), bool)
    for j in range(k + 1):
        full &= ok[j:len(px) - k + j]
    with np.errstate(invalid="ignore", divide="ignore"):
        out[k:] = np.where(full, px[k:] / px[:-k] - 1, np.nan)
    return out


def peer_adjust(r, elig, sector=None):
    """Return less the mean of other eligible stocks in the sector (whole market if no peers)."""
    x = np.where(elig, r, 0.0)
    groups = [np.arange(r.shape[1])] if sector is None else [np.flatnonzero(sector == s) for s in np.unique(sector)]
    n_all, s_all = elig.sum(1, keepdims=True), x.sum(1, keepdims=True)
    out = np.full(r.shape, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        for g in groups:
            n, s = elig[:, g].sum(1, keepdims=True), x[:, g].sum(1, keepdims=True)
            peer = np.where(n > 1, (s - x[:, g]) / (n - 1), (s_all - x[:, g]) / (n_all - 1))
            out[:, g] = r[:, g] - peer
    return np.where(elig, out, np.nan)


def ranks(sig, elig):
    """Percentile rank in (0, 1) among eligible stocks each day."""
    s = np.where(elig & np.isfinite(sig), sig, np.nan)
    order = np.argsort(np.argsort(s, axis=1, kind="stable"), axis=1, kind="stable")
    n = np.isfinite(s).sum(1, keepdims=True)
    return np.where(np.isfinite(s), (order + 0.5) / np.maximum(n, 1), np.nan)


def weights(rank, group, n_q=5, min_names=10):
    """+1/n on the top quantile, -1/n on the bottom, inside `group`; zero if a side is thin."""
    with np.errstate(invalid="ignore"):
        lo, sh = (rank > 1 - 1 / n_q) & group, (rank < 1 / n_q) & group
    nl, ns = lo.sum(1, keepdims=True), sh.sum(1, keepdims=True)
    ok = (nl >= min_names) & (ns >= min_names)
    return np.where(ok, lo / np.maximum(nl, 1) - sh / np.maximum(ns, 1), 0.0)


def backtest(w, px, hold=5, lag=1):
    """Overlapping tranches. Weights set at close t are bought at close t+lag, sold at t+lag+hold.

    Each tranche buys fixed shares worth w and is 1/hold of the book. A price that goes missing
    is carried at its last value. Returns daily gross P&L, dollar turnover and long-side P&L,
    all per $1 long and $1 short.
    """
    last = np.where(np.isfinite(px[0]), px[0], np.nan)
    T, N = px.shape
    pos = np.zeros((hold, N))
    pnl, turn, long_pnl = np.zeros(T), np.zeros(T), np.zeros(T)
    for d in range(1, T):
        cur = np.where(np.isfinite(px[d]), px[d], last)
        with np.errstate(invalid="ignore", divide="ignore"):
            g = np.where(np.isfinite(last) & (last > 0), cur / last - 1, 0.0)
        g = np.where(np.isfinite(g), g, 0.0)
        gain = pos * g
        pnl[d], long_pnl[d] = gain.sum() / hold, gain[pos > 0].sum() / hold
        pos += gain
        before = pos.sum(0)
        slot = d % hold
        pos[slot] = 0.0
        if d - lag >= 0:
            pos[slot] = np.where(np.isfinite(px[d]), w[d - lag], 0.0)
        turn[d] = np.abs(pos.sum(0) - before).sum() / hold
        last = cur
    return pnl, turn, long_pnl


def rolling_any(events, k):
    """True at t if any event fell on days t-k+1..t."""
    c = np.cumsum(np.vstack([np.zeros((1, events.shape[1]), int), events.astype(int)]), axis=0)
    out = c[1:].copy()
    out[k:] -= c[1:-k]
    return out > 0
